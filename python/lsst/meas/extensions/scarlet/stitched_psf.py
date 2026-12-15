# This file is part of meas_extensions_scarlet.
#
# Developed for the LSST Data Management System.
# This product includes software developed by the LSST Project
# (https://www.lsst.org).
# See the COPYRIGHT file at the top-level directory of this distribution
# for details of code ownership.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

from __future__ import annotations

__all__ = ["ScarletStitchedPsf"]

import operator
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, NamedTuple, cast

import lsst.geom as geom
import numpy as np
from lsst.cell_coadds import GridContainer, StitchedPsf, UniformGrid
from lsst.scarlet.lite import Box, Image, ImagePsf, Psf
from lsst.scarlet.lite.fft import Fourier, get_fft_shape
from lsst.skymap import Index2D
from numpy.typing import DTypeLike

if TYPE_CHECKING:
    from .io.stitched_psf import StitchedPsfData

# A spatial slice ``(slice(None), slice(y0, y1), slice(x0, x1))`` into a
# ``(bands, height, width)`` array: the band axis is taken whole.
_BandSlice = tuple


class _CellSlices(NamedTuple):
    """Slices that copy one cell between an image and the buffer of the cell.

    Each attribute is a ``(band, y, x)`` index tuple. The buffer of a cell
    covers the cell grown by the kernel radius (its halo). The ``*_image``
    slices index the image being convolved and the ``*_pad`` slices index
    the buffer. The ``halo_*`` slices select the part of the grown box that
    is inside the image, and the ``cell_*`` slices select the part of the
    cell that is inside the image.
    """

    halo_image: _BandSlice
    halo_pad: _BandSlice
    cell_image: _BandSlice
    cell_pad: _BandSlice


class _ConvolvePlan(NamedTuple):
    """The cells that overlap an image bounding box, and their slices.

    ``positions`` is the index of each overlapping cell in the stacked
    kernels, ``pad_shape`` is the ``(height, width)`` of the buffer of each
    cell, and ``cells`` has the slices of each cell.
    """

    positions: list[int]
    pad_shape: tuple[int, int]
    cells: list[_CellSlices]


class ScarletStitchedPsf(Psf):
    """A PSF that is constant within each cell of a cell-based coadd.

    Each cell of a cell-based coadd is an independent coadd, so the PSF is
    discontinuous at the cell boundaries. This class has one
    `~lsst.scarlet.lite.ImagePsf` for each cell, stored in the same
    `~lsst.cell_coadds.GridContainer` and `~lsst.cell_coadds.UniformGrid`
    layout as `lsst.cell_coadds.StitchedPsf`.

    `convolve` convolves each pixel with the kernel of the cell that
    contains it, and `grad` is the exact adjoint of `convolve`.

    Parameters
    ----------
    images :
        The PSF of each cell, with the indices of ``grid``. Every cell must
        have the same bands and the same kernel shape.
    grid :
        The grid of cells. An image passed to `convolve` or `grad` must be
        in the pixel coordinates of this grid.

    Raises
    ------
    ValueError
        Raised if ``images`` is empty or its cells do not fit on ``grid``.
    """

    def __init__(
        self,
        images: GridContainer[ImagePsf],
        grid: UniformGrid,
    ):
        if len(images) == 0:
            raise ValueError("A ScarletStitchedPsf requires at least one cell.")
        # Check that the cells fit on the grid.
        StitchedPsf._validate_args(images, grid)
        self._images = images
        self._grid = grid
        # Built on first use by ``_ensure_batched``.
        self._geom: list[tuple[Index2D, Box, Box]] | None = None
        self._kernel_stack: np.ndarray | None = None
        self._adjoint_stack: np.ndarray | None = None
        self._kernel_fourier: Fourier | None = None
        self._adjoint_fourier: Fourier | None = None
        # Built by ``_plan``, with the image bounding box as the key.
        self._plans: dict[tuple, _ConvolvePlan] = {}

    @property
    def images(self) -> GridContainer[ImagePsf]:
        """The PSF of each cell (`~lsst.cell_coadds.GridContainer`,
        read-only).
        """
        return self._images

    @property
    def grid(self) -> UniformGrid:
        """The grid of cells (`~lsst.cell_coadds.UniformGrid`, read-only)."""
        return self._grid

    @property
    def bands(self) -> tuple:
        """The bands of the PSF (`tuple`, read-only)."""
        return self._images.arbitrary.bands

    @property
    def dtype(self) -> DTypeLike:
        """The numpy dtype of the PSF (`numpy.dtype`, read-only)."""
        return self._images.arbitrary.dtype

    @property
    def shape(self) -> tuple[int, int]:
        """The ``(height, width)`` of the kernel in each cell
        (`tuple` [`int`, `int`], read-only).
        """
        return self._images.arbitrary.shape

    def _cell_box(self, index: Index2D) -> Box:
        """Return the bounding box of a cell, without its padding.

        `~lsst.cell_coadds.UniformGrid.bbox_of` pads the cells on the edge of
        the grid, so the box is clipped to ``grid.bbox``.

        Parameters
        ----------
        index :
            The grid index of the cell.

        Returns
        -------
        result : `~lsst.scarlet.lite.Box`
            The bounding box of the cell.
        """
        inner = self._grid.bbox_of(index).clippedTo(self._grid.bbox)
        return Box(
            (inner.getHeight(), inner.getWidth()),
            origin=(inner.getMinY(), inner.getMinX()),
        )

    def astype(self, dtype: DTypeLike) -> ScarletStitchedPsf:
        """Return a copy of this PSF cast to a new dtype.

        Parameters
        ----------
        dtype :
            The numpy dtype of the returned PSF.

        Returns
        -------
        result : `ScarletStitchedPsf`
            A copy of this PSF with every cell cast to ``dtype``.
        """
        images = self._images.rebuild_transformed(lambda psf: psf.astype(dtype))
        return ScarletStitchedPsf(images, self._grid)

    def __getitem__(self, bands: object) -> ScarletStitchedPsf:
        """Select a subset (or reordering) of bands as a new PSF.

        Parameters
        ----------
        bands :
            A band, or tuple of bands, to select from this PSF.

        Returns
        -------
        result : `ScarletStitchedPsf`
            A new `ScarletStitchedPsf` with every cell restricted to the
            requested bands, in order.
        """
        images = self._images.rebuild_transformed(lambda psf: psf[bands])
        return ScarletStitchedPsf(images, self._grid)

    def get_image(self, center: tuple[int, int] | None = None) -> Image:
        """Return the PSF image of the cell containing ``center``.

        Parameters
        ----------
        center :
            The ``(y, x)`` location in the coordinates of the grid. This is
            required, since the PSF is different in each cell.

        Returns
        -------
        result : `~lsst.scarlet.lite.Image`
            The PSF of the cell that contains ``center``.

        Raises
        ------
        ValueError
            Raised if ``center`` is `None` or is not in a cell that has a
            PSF.
        """
        if center is None:
            raise ValueError(
                "ScarletStitchedPsf.get_image requires a center; the PSF varies across cells."
            )
        y, x = center
        try:
            index = self._grid.index(geom.Point2I(x, y))
        except (ValueError, LookupError) as err:
            raise ValueError(
                f"No cell of this ScarletStitchedPsf contains the location {center}."
            ) from err
        if index not in self._images:
            raise ValueError(
                f"No cell of this ScarletStitchedPsf contains the location {center}."
            )
        return self._images[index].get_image(center)

    def to_data(self) -> StitchedPsfData:
        """Convert this PSF into a persistable data object.

        Returns
        -------
        result : `StitchedPsfData`
            The data object that serializes this PSF.
        """
        from .io.stitched_psf import StitchedPsfData

        images = self._images.rebuild_transformed(lambda psf: psf.to_data())
        return StitchedPsfData(images=images, grid=self._grid)

    @classmethod
    def from_stitched_psf(
        cls,
        psfs: Mapping[str, StitchedPsf],
        dtype: DTypeLike = np.float32,
    ) -> ScarletStitchedPsf:
        """Build a multi-band stitched PSF from per-band cell-coadd PSFs.

        The result has every cell that is in at least one band. A band that
        is missing a cell has no data there, and uses the PSF of its nearest
        cell.

        Parameters
        ----------
        psfs :
            The `~lsst.cell_coadds.StitchedPsf` of each band. The bands of
            the result are in the order of the keys, and every band must
            have the same `~lsst.cell_coadds.UniformGrid`.
        dtype :
            The numpy dtype of the PSF.

        Returns
        -------
        result : `ScarletStitchedPsf`
            The multi-band stitched PSF.

        Raises
        ------
        ValueError
            Raised if ``psfs`` is empty or the grids of the bands differ.
        """
        if len(psfs) == 0:
            raise ValueError("from_stitched_psf requires at least one band.")
        bands = tuple(psfs.keys())
        stitched = list(psfs.values())
        grid = stitched[0].grid
        for other in stitched[1:]:
            if other.grid != grid:
                raise ValueError("Per-band StitchedPsf objects must share a grid.")
        template = stitched[0].images
        images: GridContainer[ImagePsf] = GridContainer(template.shape, offset=template.offset)

        def nearest(psf: StitchedPsf, index: Index2D) -> np.ndarray:
            """Return the PSF of the cell in a band that is closest to
            ``index``.
            """
            key = min(psf.images.keys(), key=lambda i: (i.x - index.x)**2 + (i.y - index.y)**2)
            return psf.images[key].array

        # A dict removes the duplicates and keeps the order of the cells.
        for index in dict.fromkeys(index for psf in stitched for index in psf.images.keys()):
            data = np.array([nearest(psf, index) for psf in stitched], dtype=dtype)
            images[index] = ImagePsf(data, bands=bands)
        return cls(images, grid)

    def match(self, other: Psf, padding: int | None = None) -> ScarletStitchedPsf:
        """Build the difference kernel that matches ``other`` to ``self``.

        Each cell is matched independently, so the result has the
        difference kernel of each cell on the same grid.

        Parameters
        ----------
        other :
            The PSF to match from, which must be an
            `~lsst.scarlet.lite.ImagePsf` (typically the model PSF).
        padding :
            Padding to use when generating the FFT. If `None`, the
            ``padding`` of each cell is used.

        Returns
        -------
        result : `ScarletStitchedPsf`
            The difference kernel of each cell.
        """
        images = self._images.rebuild_transformed(
            lambda psf: psf.match(other, padding=padding)
        )
        return ScarletStitchedPsf(images, self._grid)

    def _ensure_batched(self) -> None:
        """Build the bounding boxes of the cells and the stacked kernels.

        The forward and adjoint kernels are each stacked into an array with
        shape ``(n_cells, bands, height, width)``, so that all of the cells
        are convolved with a single FFT.
        """
        if self._geom is not None:
            return
        order = list(self._images.keys())
        height, width = self._images.arbitrary.shape
        radius = (height // 2, width // 2)
        self._geom = []
        for index in order:
            box = self._cell_box(index)
            self._geom.append((index, box, box.grow(radius)))
        kernel_stack = np.stack([self._images[index].data for index in order])
        self._kernel_stack = kernel_stack
        # The adjoint of a convolution uses the spatially flipped kernel.
        self._adjoint_stack = np.ascontiguousarray(kernel_stack[:, :, ::-1, ::-1])
        self._kernel_fourier = Fourier(self._kernel_stack)
        self._adjoint_fourier = Fourier(self._adjoint_stack)

    def _intersecting(self, bbox: Box) -> Iterator[tuple[Index2D, Box, Box]]:
        """Yield the ``(index, cell_box, haloed_box)`` of cells overlapping
        ``bbox``.

        Parameters
        ----------
        bbox :
            The bounding box of the image being convolved.

        Yields
        ------
        cell : `tuple` [`~lsst.skymap.Index2D`, `~lsst.scarlet.lite.Box`, \
                `~lsst.scarlet.lite.Box`]
            The grid index, the bounding box and the bounding box grown by
            the kernel radius of a cell that intersects ``bbox``.
        """
        self._ensure_batched()
        assert self._geom is not None
        for index, box, pad_box in self._geom:
            if box.intersects(bbox):
                yield index, box, pad_box

    @staticmethod
    def _band_slice(region: Box, origin: tuple[int, int]) -> _BandSlice:
        """Build a ``(band, y, x)`` index tuple for ``region`` within a frame.

        Parameters
        ----------
        region :
            The box to select, in the coordinates of the grid.
        origin :
            The ``(y, x)`` origin of the array that the result indexes.

        Returns
        -------
        result : `tuple`
            ``(slice(None), slice(y0, y1), slice(x0, x1))`` taking the whole
            band axis and ``region`` along the spatial axes.
        """
        (ry, rx) = region.origin
        (rh, rw) = region.shape
        (oy, ox) = origin
        return (slice(None), slice(ry - oy, ry - oy + rh), slice(rx - ox, rx - ox + rw))

    def _plan(self, bbox: Box) -> _ConvolvePlan:
        """Return the cells that overlap ``bbox`` and their slices.

        The result is cached, since the optimizer convolves an image with
        the same bounding box in every iteration.

        Parameters
        ----------
        bbox :
            The bounding box of the image being convolved.

        Returns
        -------
        result : `_ConvolvePlan`
            The plan for ``bbox``.
        """
        key = (bbox.origin, bbox.shape)
        plan = self._plans.get(key)
        if plan is not None:
            return plan
        positions: list[int] = []
        cells: list[_CellSlices] = []
        pad_shape = (0, 0)
        for k, (_index, box, pad_box) in self._intersecting_indexed(bbox):
            positions.append(k)
            pad_shape = cast(tuple[int, int], pad_box.shape)
            halo = pad_box & bbox
            cell = box & bbox
            cells.append(
                _CellSlices(
                    halo_image=self._band_slice(halo, bbox.origin),
                    halo_pad=self._band_slice(halo, cast(tuple[int, int], pad_box.origin)),
                    cell_image=self._band_slice(cell, bbox.origin),
                    cell_pad=self._band_slice(cell, cast(tuple[int, int], pad_box.origin)),
                )
            )
        plan = _ConvolvePlan(positions=positions, pad_shape=pad_shape, cells=cells)
        self._plans[key] = plan
        return plan

    def _intersecting_indexed(self, bbox: Box) -> Iterator[tuple[int, tuple[Index2D, Box, Box]]]:
        """Yield ``(position, geometry)`` for cells overlapping ``bbox``.

        Like `_intersecting`, but also yields the position of each cell in
        the stacked kernels.

        Parameters
        ----------
        bbox :
            The bounding box of the image being convolved.

        Yields
        ------
        item : `tuple` [`int`, `tuple`]
            The position of the cell in the stacked kernels and the item
            yielded by `_intersecting`.
        """
        self._ensure_batched()
        assert self._geom is not None
        for k, (index, box, pad_box) in enumerate(self._geom):
            if box.intersects(bbox):
                yield k, (index, box, pad_box)

    def _batched_fft(
        self,
        sub_stack: np.ndarray,
        positions: list[int],
        adjoint: bool,
        cache: bool,
    ) -> np.ndarray:
        """Convolve a stack of per-cell sub-images with their cell kernels.

        The FFT has the shape of the larger of the sub-image and the kernel,
        not their sum. Each sub-image already includes a halo with the radius
        of the kernel, so wrapping does not affect the pixels of the cell.

        Parameters
        ----------
        sub_stack :
            The ``(n_selected, bands, height, width)`` stack of per-cell
            sub-images, ordered to match ``positions``.
        positions :
            The positions of the selected cells in the stacked kernels.
        adjoint :
            Whether to convolve with the spatially flipped kernels.
        cache :
            Whether to cache the kernel FFT at the working shape.

        Returns
        -------
        result : `numpy.ndarray`
            The ``(n_selected, bands, height, width)`` stack of convolved
            sub-images.
        """
        if adjoint:
            full_fourier, full_stack = self._adjoint_fourier, self._adjoint_stack
        else:
            full_fourier, full_stack = self._kernel_fourier, self._kernel_stack
        assert full_fourier is not None and full_stack is not None and self._geom is not None
        if len(positions) == len(self._geom):
            kernel_fourier = full_fourier
        else:
            kernel_fourier = Fourier(full_stack[positions])
        axes = (-2, -1)
        fft_shape = get_fft_shape(sub_stack, full_stack, padding=0, axes=axes, use_max=True)
        image_fft = Fourier(sub_stack).fft(fft_shape, axes, cache=cache)
        kernel_fft = kernel_fourier.fft(fft_shape, axes, cache=cache)
        convolved = Fourier.from_fft(
            image_fft * kernel_fft, fft_shape, sub_stack.shape, axes, sub_stack.dtype
        )
        return cast(np.ndarray, np.real(convolved.image))

    def _gather(self, image: Image, plan: _ConvolvePlan, halo: bool) -> np.ndarray:
        """Copy the sub-image of each cell into a zero-padded stack.

        Parameters
        ----------
        image :
            The multi-band image being convolved.
        plan :
            The plan for the bounding box of ``image``.
        halo :
            If `True`, copy the cell and its halo (the forward pass). If
            `False`, copy only the cell (the gradient pass).

        Returns
        -------
        result : `numpy.ndarray`
            The ``(n_selected, bands, height, width)`` stack of sub-images.
        """
        height, width = plan.pad_shape
        sub_stack = np.zeros((len(plan.positions), image.data.shape[0], height, width), dtype=image.dtype)
        data = image.data
        if halo:
            for buf, cell in zip(sub_stack, plan.cells):
                buf[cell.halo_pad] = data[cell.halo_image]
        else:
            for buf, cell in zip(sub_stack, plan.cells):
                buf[cell.cell_pad] = data[cell.cell_image]
        return sub_stack

    def _require_intersection(self, bbox: Box) -> None:
        """Raise if no cell of this PSF overlaps ``bbox``.

        The result of the convolution would otherwise be zero everywhere.
        This usually means that the image is not in the coordinates of the
        grid, for example an array with an origin of ``(0, 0)``.

        Parameters
        ----------
        bbox :
            The bounding box of the image being convolved.

        Raises
        ------
        ValueError
            Raised if ``bbox`` does not intersect any cell.
        """
        self._ensure_batched()
        assert self._geom is not None
        if any(box.intersects(bbox) for _, box, _ in self._geom):
            return
        grid_bbox = self._grid.bbox
        raise ValueError(
            f"The image bounding box {bbox} does not intersect any cell of this "
            f"ScarletStitchedPsf (grid x=[{grid_bbox.getMinX()}, {grid_bbox.getMaxX()}], "
            f"y=[{grid_bbox.getMinY()}, {grid_bbox.getMaxY()}]). Check that the image's "
            "yx0 is in the PSF grid's absolute coordinate frame."
        )

    def _cell_boxes(self, bbox: Box) -> list[Box]:
        """Return the bounding box of each cell that overlaps ``bbox``.

        Parameters
        ----------
        bbox :
            The bounding box of an image, in the coordinates of the grid.

        Returns
        -------
        result : `list` [`~lsst.scarlet.lite.Box`]
            The part of each cell that is inside ``bbox``, in the order of
            `_cell_lipschitz`.

        Raises
        ------
        ValueError
            Raised if ``bbox`` does not intersect any cell.
        """
        self._require_intersection(bbox)
        return [box & bbox for _, box, _ in self._intersecting(bbox)]

    def _cell_lipschitz(self, bbox: Box) -> np.ndarray:
        """Calculate the Lipschitz constant of each cell that overlaps
        ``bbox``.

        Convolution with the kernel of a single cell has the constant
        ``L = max_k |K(k)|**2``, where ``K`` is the Fourier transform of the
        kernel.

        Parameters
        ----------
        bbox :
            The bounding box of the image being fit, in the coordinates of
            the grid.

        Returns
        -------
        result : `numpy.ndarray`
            The ``(n_cells, bands)`` array of constants, in the order of
            `_cell_boxes`.

        Raises
        ------
        ValueError
            Raised if ``bbox`` does not intersect any cell.
        """
        self._require_intersection(bbox)
        plan = self._plan(bbox)
        assert self._kernel_stack is not None
        height, width = self._kernel_stack.shape[-2:]
        # Sample the Fourier transform at least four times more finely than
        # the FFT of the kernel alone, so that its maximum is not missed.
        fft_shape = (max(plan.pad_shape[0], 4 * height), max(plan.pad_shape[1], 4 * width))
        result = np.zeros((len(plan.positions), self._kernel_stack.shape[1]), dtype=float)
        for n, position in enumerate(plan.positions):
            otf = np.fft.rfft2(self._kernel_stack[position], s=fft_shape)
            result[n] = np.max(np.abs(otf) ** 2, axis=(-2, -1))
        return result

    def _lipschitz_image(self, bbox: Box) -> np.ndarray:
        """Estimate the local Lipschitz constant of the gradient of
        ``0.5 * ||convolve(x) - y||**2`` at each pixel of ``bbox``.

        A pixel of ``x`` contributes to every cell that has it in its halo,
        so the value of a pixel is the largest constant from
        `_cell_lipschitz` of those cells. An optimizer can use ``1 / L`` as
        a per-pixel step, which is only small near the cells that require a
        small step.

        Parameters
        ----------
        bbox :
            The bounding box of the image being fit, in the coordinates of
            the grid.

        Returns
        -------
        result : `numpy.ndarray`
            The ``(bands, height, width)`` array of constants. It is zero
            in the pixels that are not in the halo of any cell.

        Raises
        ------
        ValueError
            Raised if ``bbox`` does not intersect any cell.
        """
        lipschitz = self._cell_lipschitz(bbox)
        plan = self._plan(bbox)
        result = np.zeros((lipschitz.shape[1], *bbox.shape), dtype=float)
        for value, cell in zip(lipschitz, plan.cells):
            halo = result[cell.halo_image]
            np.maximum(halo, value[:, None, None], out=halo)
        return result

    def convolve(self, image: Image, mode: str | None = None, cache: bool = False) -> Image:
        """Apply this PSF's forward convolution operator to ``image``.

        Each pixel is convolved with the kernel of the cell that contains
        it. For each cell, the image is cut out over the cell grown by the
        kernel radius and convolved with the kernel of the cell, and the
        pixels of the cell are copied to the output.

        Parameters
        ----------
        image :
            The multi-band image to convolve, which may cover only part of
            the grid.
        mode :
            The convolution mode, ``"fft"`` or ``"real"``. If `None`,
            ``"fft"`` is used.
        cache :
            Whether to cache the FFT of the kernels at the working shape.

        Returns
        -------
        result : `~lsst.scarlet.lite.Image`
            The convolved image, with the bands and bounding box of ``image``.

        Raises
        ------
        ValueError
            Raised if ``mode`` is neither ``"fft"`` nor ``"real"``, or if
            ``image`` does not intersect any cell.
        """
        if mode is None:
            mode = "fft"
        if mode not in ("fft", "real"):
            raise ValueError(f"mode must be either 'fft' or 'real', got {mode}")
        result = Image.from_box(image.bbox, bands=image.bands, dtype=image.dtype)
        self._require_intersection(image.bbox)
        if mode == "real":
            # Real-space convolution is not batched.
            for index, box, pad_box in self._intersecting(image.bbox):
                clipped = box & image.bbox
                sub = image.project(bbox=pad_box)
                convolved = self._images[index].convolve(sub, mode=mode, cache=cache)
                result[clipped] = convolved[clipped]
            return result
        plan = self._plan(image.bbox)
        sub_stack = self._gather(image, plan, halo=True)
        convolved = self._batched_fft(sub_stack, plan.positions, adjoint=False, cache=cache)
        out = result.data
        for buf, cell in zip(convolved, plan.cells):
            out[cell.cell_image] = buf[cell.cell_pad]
        return result

    def grad(self, image: Image, mode: str | None = None, cache: bool = False) -> Image:
        """Apply the adjoint of `convolve` to ``image`` (the gradient pass).

        For each cell, the image is cut out over the cell, zero-padded by
        the kernel radius and convolved with the flipped kernel of the cell,
        and the full padded result is added to the output. A pixel near a
        cell boundary receives a contribution from each neighboring cell.

        Parameters
        ----------
        image :
            The multi-band gradient image to convolve, which may cover only
            part of the grid.
        mode :
            The convolution mode, ``"fft"`` or ``"real"``. If `None`,
            ``"fft"`` is used.
        cache :
            Whether to cache the FFT of the adjoint kernels at the working
            shape.

        Returns
        -------
        result : `~lsst.scarlet.lite.Image`
            The result of applying the adjoint convolution to ``image``.

        Raises
        ------
        ValueError
            Raised if ``mode`` is neither ``"fft"`` nor ``"real"``, or if
            ``image`` does not intersect any cell.
        """
        if mode is None:
            mode = "fft"
        if mode not in ("fft", "real"):
            raise ValueError(f"mode must be either 'fft' or 'real', got {mode}")
        result = Image.from_box(image.bbox, bands=image.bands, dtype=image.dtype)
        self._require_intersection(image.bbox)
        if mode == "real":
            for index, box, pad_box in self._intersecting(image.bbox):
                clipped = box & image.bbox
                sub = image[clipped].project(bbox=pad_box)
                convolved = self._images[index].grad(sub, mode=mode, cache=cache)
                result.insert(convolved, op=operator.add)
            return result
        plan = self._plan(image.bbox)
        # Adding the full halo of each cell, not only the cell itself, is
        # what makes this the adjoint of ``convolve``.
        sub_stack = self._gather(image, plan, halo=False)
        convolved = self._batched_fft(sub_stack, plan.positions, adjoint=True, cache=cache)
        out = result.data
        for buf, cell in zip(convolved, plan.cells):
            out[cell.halo_image] += buf[cell.halo_pad]
        return result
