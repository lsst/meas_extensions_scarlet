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

from typing import Sequence

import astropy.units as u
import lsst.geom as geom
import lsst.scarlet.lite as scl
import numpy as np
import lsst.meas.extensions.scarlet as mes
from lsst.afw.detection import GaussianPsf, InvalidPsfError, Psf
from lsst.cell_coadds import GridContainer, StitchedPsf, UniformGrid
from lsst.images import (
    YX,
    Box,
    Image,
    MaskSchema,
    Polygon,
    TractFrame,
    get_legacy_deep_coadd_mask_planes,
)
from lsst.images.cells import (
    CellCoadd,
    CellField,
    CellGrid,
    CellGridBounds,
    CellIJ,
    CellPointSpreadFunction,
    CoaddProvenance,
    PatchDefinition,
)
from lsst.images.tests import make_random_sky_projection
from lsst.skymap import Index2D


class BadPsf(Psf):
    """A PSF that is only valid at a single point."""

    def __init__(self, validPoint: geom.Point2D, psf: GaussianPsf):
        self.validPoint = validPoint
        self.psf = psf
        super().__init__()

    def computeKernelImage(self, location: geom.Point2D):
        if location == self.validPoint:
            return self.psf.computeKernelImage(location)
        raise InvalidPsfError(f"Invalid PSF at location {location}")


class DeblenderTestModel:
    center: tuple[float, float]
    spectrum: np.ndarray
    morph: np.ndarray
    bbox: scl.Box
    bands: Sequence[str]

    def render(self, psf: np.ndarray) -> scl.Image:
        model = self.spectrum[:, None, None]*self.morph[None, :, :]
        if len(psf.shape) == 2:
            psf = np.repeat(psf[None, :, :], model.shape[0], axis=0)
        model = mes.utils.multiband_convolve(model, psf)
        return scl.Image(model, bands=self.bands, yx0=self.bbox.origin)


class SersicModel(DeblenderTestModel):
    def __init__(
        self,
        center: tuple[int, int],
        major: float,
        minor: float,
        radius: int,
        theta: float,
        n: float,
        spectrum: np.ndarray,
        bands: Sequence[str],
    ):
        self.center = center
        self.spectrum = spectrum.astype(np.float32)
        self.bands = bands
        bbox = scl.Box((2*radius+1, 2*radius+1), (center[0]-radius, center[1]-radius))
        self.bbox = bbox
        frame = scl.models.parametric.EllipseFrame(
            center[0],
            center[1],
            major,
            minor,
            theta,
            bbox,
        )
        morph = scl.models.parametric.sersic((n,), frame).astype(np.float32)
        self.morph = morph/np.max(morph)


class PsfModel(DeblenderTestModel):
    def __init__(
        self,
        center,
        spectrum: np.ndarray,
        bands: Sequence[str],
        radius: int = 7,
    ):
        self.center = center
        self.spectrum = spectrum.astype(np.float32)
        self.bands = bands
        bbox = scl.Box((2*radius+1, 2*radius+1), (center[0]-radius, center[1]-radius))
        self.bbox = bbox
        self.morph = np.zeros(bbox.shape, dtype=np.float32)
        _center = (self.morph.shape[0]-1)//2, (self.morph.shape[1]-1)//2
        self.morph[*_center] = 1


def makeStitchedPsf(
    sigma: float = 1.0,
    cell: int = 15,
    grid: int = 2,
    kernel: int = 11,
    origin: tuple[int, int] = (0, 0),
) -> StitchedPsf:
    """Build a single-band ``lsst.cell_coadds.StitchedPsf`` of Gaussians.

    Every cell has the same normalized Gaussian kernel. This is the type of
    PSF that ``StitchedCoadd.asExposure`` attaches to a cell-based coadd.

    Parameters
    ----------
    sigma :
        The Gaussian sigma of the per-cell kernel.
    cell :
        The side length of each (square) grid cell.
    grid :
        The number of cells along each axis.
    kernel :
        The side length of each (square) PSF kernel image.
    origin :
        The ``(x, y)`` minimum of the grid's bounding box.

    Returns
    -------
    result :
        The assembled single-band stitched PSF, spanning
        ``[origin, origin + cell * grid)`` on each axis.
    """
    uniformGrid = UniformGrid(
        geom.Extent2I(cell, cell),
        Index2D(x=grid, y=grid),
        padding=0,
        min=geom.Point2I(*origin),
    )
    images = GridContainer(Index2D(x=grid, y=grid))
    kernelImage = GaussianPsf(kernel, kernel, sigma).computeKernelImage(
        geom.Point2D(0, 0)
    )
    for iy in range(grid):
        for ix in range(grid):
            images[Index2D(x=ix, y=iy)] = kernelImage
    return StitchedPsf(images, uniformGrid)


def makeCellCoadd(cell: int = 15, grid: int = 2) -> CellCoadd:
    """Build a ``lsst.images.cells.CellCoadd`` with one bright pixel.

    Parameters
    ----------
    cell :
        The side length of each (square) grid cell.
    grid :
        The number of cells along each axis, at least 2.

    Returns
    -------
    result :
        An r-band coadd of two LSSTCam visits that has every optional
        component. The last cell is missing.
    """
    size = cell * grid
    bbox = Box.factory[0:size, 0:size]
    cellGrid = CellGrid(bbox=bbox, cell_shape=YX(y=cell, x=cell))
    kernel = GaussianPsf(11, 11, 1.4).computeKernelImage(geom.Point2D(0, 0)).array
    image = np.zeros((size, size), dtype=np.float32)
    image[size // 2, size // 2] = 100

    last = CellIJ(i=grid - 1, j=grid - 1)
    bounds = CellGridBounds(grid=cellGrid, bbox=bbox, missing=frozenset([last]))
    kernels = np.tile(kernel, (grid, grid, 1, 1))
    kernels[last.i, last.j] = np.nan
    apCorr = np.full((grid, grid), 1.1)
    apCorr[last.i, last.j] = np.nan

    inputs = CoaddProvenance.make_empty_input_table(2)
    inputs["instrument"] = "LSSTCam"
    inputs["physical_filter"] = "r_57"
    inputs["visit"] = [2025052000101, 2025052000102]
    inputs["detector"] = [1, 94]
    inputs["day_obs"] = 20250520
    for n in range(len(inputs)):
        inputs["polygon"][n] = Polygon(x_vertices=[0, size, size, 0], y_vertices=[0, 0, size, size])
    contributions = CoaddProvenance.make_empty_contribution_table(3)
    contributions["instrument"] = "LSSTCam"
    contributions["visit"] = [2025052000101, 2025052000101, 2025052000102]
    contributions["detector"] = [1, 1, 94]
    contributions["cell_i"] = [0, 0, 1]
    contributions["cell_j"] = [0, 1, 0]
    contributions["weight"] = [0.25, 0.25, 0.75]

    coadd = CellCoadd(
        Image(
            image,
            bbox=bbox,
            unit=u.nJy,
            sky_projection=make_random_sky_projection(
                np.random.default_rng(0), TractFrame(skymap="skymap", tract=0, bbox=bbox), bbox
            ),
        ),
        mask_schema=MaskSchema(list(get_legacy_deep_coadd_mask_planes().values())),
        variance=Image(np.ones_like(image), bbox=bbox, unit=u.nJy**2),
        band="r",
        mask_fractions={"REJECTED": Image(np.full_like(image, 0.1), bbox=bbox)},
        noise_realizations=[Image(np.ones_like(image), bbox=bbox)],
        psf=CellPointSpreadFunction(kernels, bounds=bounds),
        aperture_corrections={"base_PsfFlux": CellField(bounds, apCorr)},
        patch=PatchDefinition(id=0, index=YX(y=0, x=0), inner_bbox=bbox, cells=cellGrid),
        provenance=CoaddProvenance(inputs=inputs, contributions=contributions),
    )
    coadd.mask.set("SATURATED", coadd.image.array > 0)
    coadd.metadata["key"] = "value"
    return coadd


def initData(
    models: list[DeblenderTestModel],
    modelPsf: np.ndarray,
    imagePsf: np.ndarray,
) -> tuple[scl.Image, scl.Image]:
    # Find the bounding box that contains all of the models
    bbox = models[0].bbox
    bands = models[0].bands
    for model in models[1:]:
        bbox = bbox | model.bbox
        assert bands == model.bands
    bbox = bbox.grow(5)

    for dim in bbox.origin:
        if dim < 0:
            raise ValueError("Invalid setup, at least one source has a footprint below (0, 0)")

    deconvolved = scl.Image.from_box(bbox, bands=bands, dtype=modelPsf.dtype)
    convolved = scl.Image.from_box(bbox, bands=bands, dtype=imagePsf.dtype)
    for model in models:
        deconvolved += model.render(modelPsf)
        convolved += model.render(imagePsf)
    return deconvolved, convolved
