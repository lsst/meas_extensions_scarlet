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

import dataclasses
import logging
import time

import lsst.afw.detection as afwDet
import lsst.afw.image as afwImage
import lsst.afw.math as afwMath
import lsst.afw.table as afwTable
import lsst.images as imgs
import lsst.meas.algorithms as measAlg
import lsst.pex.config as pexConfig
import lsst.pipe.base as pipeBase
import lsst.pipe.base.connectionTypes as cT
import lsst.scarlet.lite as scl
import numpy as np
from lsst.images.cells import CellCoadd
from deprecated.sphinx import deprecated
from lsst.cell_coadds import StitchedPsf

from . import utils
from .stitched_psf import ScarletStitchedPsf

log = logging.getLogger(__name__)

__all__ = [
    "DeconvolveExposureTask",
    "DeconvolveExposureConfig",
    "DeconvolveExposureConnections",
]


def calculateUpdateStep(
    observation: scl.Observation,
    safety: float = 1.0,
    defaultStep: float = 0.1,
) -> float | np.ndarray:
    """Calculate the step size for deconvolution.

    The deconvolution minimizes ``0.5 * ||A x - y||**2``, where ``A`` is
    convolution with ``observation.diff_kernel``. The gradient of this loss
    is Lipschitz with constant ``L = max_k |K(k)|**2``, where ``K`` is the
    Fourier transform of the kernel. FISTA only converges for a step of at
    most ``1 / L``. Gradient descent converges for any step below ``2 / L``
    but uses the same step.

    For a `ScarletStitchedPsf`, ``L`` is different in each cell. A single
    step would have to be small enough for the cell with the largest
    ``L``, which slows the convergence of every other cell. The result is
    instead an image that has the step of each cell in the pixels that
    contribute to that cell.

    Parameters
    ----------
    observation :
        Scarlet lite Observation.
    safety :
        Factor in ``(0, 1]`` that multiplies the step ``1 / L``.
    defaultStep :
        Step used where ``L`` is not finite and positive.

    Returns
    -------
    step : `float` or `numpy.ndarray`
        The step size ``safety / L``. This is an array with the shape and
        dtype of ``observation.images`` if the kernel is a
        `ScarletStitchedPsf`, otherwise it is a `float`.
    """
    kernel = observation.diff_kernel
    if kernel is None:
        # Without PSF matching A is the identity, so L = 1.
        return safety

    if isinstance(kernel, ScarletStitchedPsf):
        lipschitzImage = kernel._lipschitz_image(observation.bbox)
        valid = np.isfinite(lipschitzImage) & (lipschitzImage > 0)
        step = np.full(lipschitzImage.shape, defaultStep, dtype=observation.images.dtype)
        step[valid] = safety / lipschitzImage[valid]
        return step

    lipschitz = _kernelLipschitz(observation)

    if not np.isfinite(lipschitz) or lipschitz <= 0:
        return defaultStep

    return safety / lipschitz


def _kernelLipschitz(observation: scl.Observation) -> float:
    """Calculate the Lipschitz constant of a spatially constant kernel.

    Parameters
    ----------
    observation :
        Scarlet lite Observation with a ``diff_kernel`` that is not a
        `ScarletStitchedPsf`.

    Returns
    -------
    lipschitz : `float`
        The constant ``L`` described in `calculateUpdateStep`.
    """
    center = tuple(int(round(c)) for c in observation.bbox.center)
    kernelImage = observation.diff_kernel.get_image(center)
    data = kernelImage.data
    if data.ndim == 2:
        # The image of a band-less PSF is 2D.
        data = data[None]

    # Use the FFT shape of the convolution, so that |K|**2 are the
    # eigenvalues of the discrete operator.
    axes = (1, 2)
    fftShape = scl.fft.get_fft_shape(observation.images.shape, data.shape, axes=axes)
    otf = scl.ImagePsf(data).fourier.fft(fftShape, axes)
    return float(np.max(np.abs(otf) ** 2))


def _cellLipschitz(observation: scl.Observation) -> list[float]:
    """Calculate the Lipschitz constant of each cell of the kernel.

    Parameters
    ----------
    observation :
        Scarlet lite Observation.

    Returns
    -------
    lipschitz : `list` [`float`]
        The constant ``L`` described in `calculateUpdateStep` for each cell
        of a `ScarletStitchedPsf` that overlaps the observation, in the
        order of `ScarletStitchedPsf._cell_boxes`. For any other kernel
        there is a single value.
    """
    kernel = observation.diff_kernel
    if kernel is None:
        return [1.0]
    if isinstance(kernel, ScarletStitchedPsf):
        return [float(value) for value in kernel._cell_lipschitz(observation.bbox).max(axis=1)]
    return [_kernelLipschitz(observation)]


def _capKernelAmplitude(kernel: np.ndarray, nIter: int = 10) -> np.ndarray:
    """Limit the amplitude of the Fourier transform of a kernel to one.

    A difference kernel with an amplitude greater than one amplifies that
    frequency of the model. This happens where the Fourier transform of
    the model PSF is close to zero and the observed PSF is noisy. The
    amplitude is clipped to one without changing the phase, and the result
    is truncated to the shape of the kernel. The truncation increases the
    amplitude again, so the two steps are repeated.

    Parameters
    ----------
    kernel :
        The ``(bands, height, width)`` kernel.
    nIter :
        The maximum number of times to clip and truncate the kernel.

    Returns
    -------
    result : `numpy.ndarray`
        The kernel with a maximum amplitude that is closer to one. This is
        ``kernel`` itself if its amplitude is not greater than one.
    """
    height, width = kernel.shape[-2:]
    fftShape = (4 * height, 4 * width)
    result = kernel
    for _ in range(nIter):
        otf = np.fft.rfft2(result, s=fftShape)
        amplitude = np.abs(otf)
        # A kernel that sums to one has an amplitude of one, to within the
        # precision of its dtype, so a tolerance is required.
        if not np.max(amplitude) > 1.001:
            break
        otf /= np.maximum(amplitude, 1)
        result = np.fft.irfft2(otf, s=fftShape)[..., :height, :width]
    return result.astype(kernel.dtype, copy=False)


def _capDiffKernel(observation: scl.Observation, nIter: int = 10) -> None:
    """Apply `_capKernelAmplitude` to the difference kernel of an
    observation.

    Parameters
    ----------
    observation :
        Scarlet lite Observation. Its ``diff_kernel`` is replaced.
    nIter :
        The maximum number of times to clip and truncate each kernel.
    """
    kernel = observation.diff_kernel
    if kernel is None:
        return

    def cap(psf: scl.ImagePsf) -> scl.ImagePsf:
        return scl.ImagePsf(_capKernelAmplitude(psf.data, nIter), bands=psf.bands, padding=psf.padding)

    if isinstance(kernel, ScarletStitchedPsf):
        observation.diff_kernel = ScarletStitchedPsf(kernel.images.rebuild_transformed(cap), kernel.grid)
    elif isinstance(kernel, scl.ImagePsf):
        observation.diff_kernel = cap(kernel)
    else:
        raise NotImplementedError(f"Cannot cap the amplitude of a {type(kernel).__name__}")


def scarletImagePsfToLsst(psf: scl.ImagePsf) -> measAlg.KernelPsf:
    """Convert a scarlet lite `ImagePsf` to an LSST PSF.

    Parameters
    ----------
    psf :
        The PSF to convert. Only the first band is used.

    Returns
    -------
    lsstPsf : `lsst.meas.algorithms.KernelPsf`
        A spatially constant PSF with the same kernel image.
    """
    # FixedKernel requires an ImageD with odd dimensions.
    kernelImage = afwImage.ImageD(np.ascontiguousarray(psf.data[0], dtype=np.float64))
    kernel = afwMath.FixedKernel(kernelImage)
    return measAlg.KernelPsf(kernel)


@deprecated(
    reason=(
        "Use `calculateUpdateStep` instead, which calculates the step from "
        "the PSF. Will be removed after v31."
    ),
    version="v30.0",
    category=FutureWarning,
)
def calculate_update_step(
    observation: scl.Observation,
    min_scale: float = 0.01,
    default_scale: float = 0.1,
) -> float:
    """Calculate the scale factor for the update step in deconvolution.

    For most images this will be 1.0 but for images with low SNR
    and/or high sparsity (for example LSST u-band images) the scale
    factor will be less than 1.0.

    Parameters
    ----------
    observation :
        Scarlet lite Observation.

    min_scale :
        Minimum allowed scale factor.

    default_scale :
        Default scale factor to return if noise level is non-finite.

    Returns
    -------
    scale : float
        Scale factor for the update step.
    """
    # Calculate sparsity as fraction of unmasked pixels significantly
    # above noise. Pixels with zero weight (border, NO_DATA, BAD) are
    # excluded from both numerator and denominator so heavily masked
    # inputs are not biased toward a small step.
    noiseLevel = observation.noise_rms[0]
    # Guard against non-finite or non-positive noise levels
    if noiseLevel <= 0 or not np.isfinite(noiseLevel):
        return default_scale
    image = observation.images.data[0]
    validMask = observation.weights.data[0] > 0
    validPixels = np.sum(validMask)
    if validPixels == 0:
        return default_scale
    signalMask = (image > 3*noiseLevel) & validMask
    signalPixels = np.sum(signalMask)
    sparsity = signalPixels / validPixels

    if np.any(signalMask):
        medianSignal = np.median(image[signalMask])
        snr = medianSignal / noiseLevel
    else:
        snr = 1.0

    # Scale factor that decreases with sparsity and increases with SNR
    scale = min(1.0, (sparsity * np.sqrt(snr)) / 0.1)

    return max(min_scale, scale)


class DeconvolveExposureConnections(
    pipeBase.PipelineTaskConnections,
    dimensions=("tract", "patch", "skymap", "band"),
    defaultTemplates={"inputCoaddName": "deep"},
):
    """Connections for DeconvolveExposureTask"""

    coadd = cT.Input(
        doc="Exposure to deconvolve",
        name="{inputCoaddName}Coadd_calexp",
        storageClass="ExposureF",
        dimensions=("tract", "patch", "band", "skymap"),
    )

    coadd_cell = cT.Input(
        doc="Exposure on which to run deblending",
        name="{inputCoaddName}CoaddCell",
        storageClass="MultipleCellCoadd",
        dimensions=("tract", "patch", "band", "skymap")
    )

    background = cT.Input(
        doc="Background model to subtract from the cell-based coadd",
        name="{inputCoaddName}Coadd_calexp_background",
        storageClass="Background",
        dimensions=("tract", "patch", "band", "skymap")
    )

    catalog = cT.Input(
        doc="Catalog of sources detected in the deconvolved image",
        name="{inputCoaddName}Coadd_mergeDet",
        storageClass="SourceCatalog",
        dimensions=("tract", "patch", "skymap"),
    )

    deconvolved = cT.Output(
        doc="Deconvolved exposure",
        name="deconvolved_{inputCoaddName}_coadd",
        storageClass="ExposureF",
        dimensions=("tract", "patch", "band", "skymap"),
    )

    def __init__(self, *, config=None):
        if not config.useFootprints:
            # Deconvolution will not use input catalog if
            # footprints are not used
            self.inputs.remove("catalog")
        if config.imageType == "future":
            self.coadd = dataclasses.replace(self.coadd, storageClass="CellCoadd")
            self.deconvolved = dataclasses.replace(self.deconvolved, storageClass="MaskedImageV2")
            del self.coadd_cell
            del self.background
        elif config.useCellCoadds:
            del self.coadd
        else:
            del self.coadd_cell
            del self.background


class DeconvolveExposureConfig(
    pipeBase.PipelineTaskConfig,
    pipelineConnections=DeconvolveExposureConnections,
):
    """Configuration for DeconvolveExposureTask"""

    maxIter = pexConfig.Field[int](
        doc="Maximum number of iterations",
        default=25,
    )
    minIter = pexConfig.Field[int](
        doc="Minimum number of iterations",
        default=5,
    )
    eRel = pexConfig.Field[float](
        doc="Relative error threshold",
        default=3e-3,
    )
    modelPsfSigma = pexConfig.Field[float](
        default=0.8, doc="Sigma of the Gaussian model PSF, in pixels."
    )
    backgroundThreshold = pexConfig.Field[float](
        default=0,
        doc="Threshold for background subtraction. "
        "Pixels in the fit below this threshold will be set to zero",
    )
    badMask = pexConfig.ListField[str](
        default=utils.defaultBadPixelMasks,
        doc="Mask planes of the pixels that are given zero weight in the fit.",
    )
    useFootprints = pexConfig.Field[bool](
        default=True,
        doc="Use footprints to constrain the deconvolved model",
    )
    useCellCoadds = pexConfig.Field[bool](
        doc="Use cell-based coadd instead of regular coadd?",
        default=False,
    )
    imageType = pexConfig.ChoiceField[str](
        "Which image type to read and write. "
        "This option only directly affects connection storage classes and hence 'runQuantum'; the 'run' "
        "method behavior is determined by which type is actually passed in.",
        allowed={
            "legacy": (
                "Read a lsst.cell_coadds.MultipleCellCoadd and restore 'background' (if useCellCoadd) or "
                "lsst.afw.image.Exposure (if not useCellCoadd), and write an lsst.afw.image.Exposure."
            ),
            "future": (
                "Read a lsst.images.cells.CellCoadd via 'connections.coadd' and write an "
                "lsst.images.MaskedImage.  The useCellCoadd option will be ignored."
            ),
        },
        optional=False,
        default="legacy",
    )
    useStitchedPsf = pexConfig.Field[bool](
        doc="Whether to convolve each cell of a cell-based coadd with its own "
        "PSF. This is more accurate than using the PSF at the center of the "
        "image for every pixel, but much slower. Ignored for a coadd whose "
        "PSF is not a ``StitchedPsf``.",
        default=False,
    )
    useFista = pexConfig.Field[bool](
        doc="Whether to use FISTA (Beck & Teboulle 2009) in place of gradient "
        "ascent. FISTA converges in fewer iterations but requires a "
        "constant step, so the step is not halved when the loss increases.",
        default=True,
    )
    capDiffKernel = pexConfig.Field[bool](
        doc="Whether to limit the amplitude of the Fourier transform of the "
        "difference kernel to one. A larger amplitude amplifies the noise "
        "in the PSF and requires a smaller step. This is a prototype.",
        default=False,
    )
    useZeroInit = pexConfig.Field[bool](
        doc="Whether to initialize the deconvolved image with zeros in place "
        "of the observed image.",
        default=False,
    )


class DeconvolveExposureTask(pipeBase.PipelineTask):
    """Deconvolve an Exposure using scarlet lite."""

    ConfigClass = DeconvolveExposureConfig
    _DefaultName = "deconvolveExposure"

    def __init__(self, initInputs=None, **kwargs):
        if initInputs is None:
            initInputs = {}
        super().__init__(initInputs=initInputs, **kwargs)

    def runQuantum(self, butlerQC, inputRefs, outputRefs):
        inputs = butlerQC.get(inputRefs)

        match self.config.imageType:
            case "legacy":
                if self.config.useCellCoadds:
                    band = inputRefs.coadd_cell.dataId['band']
                    cellCoadd = inputs.pop('coadd_cell')
                    background = inputs.pop('background')
                    coadd = cellCoadd.stitch().asExposure()
                    coadd.image -= background.getImage()
                else:
                    coadd = inputs.pop("coadd")
                    band = inputRefs.coadd.dataId['band']
            case "future":
                coadd = inputs.pop("coadd")
                band = inputRefs.coadd.dataId['band']
            case _:
                raise AssertionError(f"Invalid choice {self.config.imageType!r} for imageType.")

        catalog = inputs.pop('catalog', None)

        assert not inputs, "runQuantum got more inputs than expected."
        outputs = self.run(
            coadd=coadd,
            catalog=catalog,
            band=band,
        )
        butlerQC.put(outputs, outputRefs)

    def run(
        self,
        coadd: afwImage.Exposure | CellCoadd,
        catalog: afwTable.SourceCatalog | None = None,
        band: str = 'dummy'
    ) -> pipeBase.Struct:
        """Deconvolve an Exposure

        Parameters
        ----------
        coadd :
            Coadd image to deconvolve

        catalog :
            Catalog of sources detected in the merged catalog.
            This is used to supress noise in regions with no
            significant flux about the noise in the coadds.

        band :
            Band of the coadd image.
            Since this is a single band task the band isn't really necessary
            but can be useful for debugging so we keep it as a parameter.

        Returns
        -------
        deconvolved : `pipeBase.Struct`
            Deconvolved exposure (if an `lsst.afw.image.Exposure` is provided;
            an `lsst.images.MaskedImage` if an `lsst.images.cells.CellCoadd`
            is provided).
        """
        futureInputImage = None
        if isinstance(coadd, CellCoadd):
            # For now we just convert the future CellCoadd into an Exposure for
            # the bulk of the work, and convert the result back at the end (we
            # just convert to MaskedImage because we don't need to duplicate
            # the structured metadata). Converting the internals to use
            # lsst.images types would be disruptive but could take advantage of
            # the fact that the lsst.images.CellPointSpreadFunction type knows
            # which cells are missing and could probably do a better job of
            # picking a decent representative PSF for the full image, but it
            # would be cleanest to do that while rewriting some of the utility
            # functions to work exclusively with lsst.images types, and that
            # looks like it might be disruptive.
            futureInputImage = coadd
            coadd = coadd.to_legacy()
        observation = self._buildObservation(coadd, catalog, band)

        # Build the per-pixel footprint mask from the catalog, if one
        # was supplied, so the deconvolution loop only needs to know
        # about the mask itself rather than how it was derived.
        if catalog is not None:
            bbox = coadd.getBBox()
            width, height = bbox.getDimensions()
            x0, y0 = bbox.getMin()
            footprintImage = afwDet.footprintsToNumpy(
                catalog, shape=(height, width), xy0=(x0, y0)
            )
        else:
            footprintImage = None

        model, loss = self._deconvolve(observation, footprintImage=footprintImage)

        deconvolved = self._modelToExposure(model.data[0], coadd, observation.model_psf)
        if futureInputImage:
            deconvolved = imgs.MaskedImage.from_legacy(
                deconvolved.maskedImage,
                unit=futureInputImage.unit,
                plane_map=imgs.get_legacy_deep_coadd_mask_planes(),
                sky_projection=futureInputImage.sky_projection,
            )
        return pipeBase.Struct(deconvolved=deconvolved, loss=loss)

    def _buildObservation(
        self,
        coadd: afwImage.Exposure,
        catalog: afwTable.SourceCatalog | None = None,
        band: str = 'dummy'
    ) -> scl.Observation:
        """Build a scarlet lite Observation from an Exposure.

        We don't actually use scarlet, but the optimized convolutions
        using scarlet data products are still useful.

        Parameters
        ----------
        coadd :
            Coadd image to deconvolve.
        catalog :
            Catalog of sources.
            This is used to find a location for the PSF if it cannot be
            generated at the center of the coadd.

        band :
            Band of the coadd image.

        """
        bands = (band,)
        model_psf = scl.utils.integrated_circular_gaussian(sigma=self.config.modelPsfSigma)

        # Give zero weight to non-finite pixels
        weights = np.ones_like(coadd.image.array)
        weights[~np.isfinite(coadd.image.array)] = 0

        image = coadd.image.array.copy()
        # Set non-finite pixels to zero
        image[~np.isfinite(image)] = 0.0

        coaddPsf = coadd.getPsf()
        if self.config.useStitchedPsf and isinstance(coaddPsf, StitchedPsf):
            # A StitchedPsf can be evaluated anywhere in the coadd, so the
            # catalog is not needed to find a location with a valid PSF.
            observedPsf: scl.Psf = ScarletStitchedPsf.from_stitched_psf(
                {band: coaddPsf}, dtype=image.dtype
            )
        else:
            psfCenter = coadd.getBBox().getCenter()
            if catalog is not None:
                psf, _, _ = utils.computeNearestPsf(coadd, catalog, band, psfCenter)
                if psf is None:
                    # There were no valid locations from
                    # which a PSF could be obtained
                    raise pipeBase.NoWorkFound("No valid PSF could be obtained for deconvolution")
                psf = psf.array
            else:
                psf = coaddPsf.computeKernelImage(psfCenter).array
            observedPsf = scl.ImagePsf(psf[None], bands=bands)

        badPixels = coadd.mask.getPlaneBitMask(self.config.badMask)
        mask = coadd.mask.array & badPixels
        weights[mask > 0] = 0

        observation = scl.Observation(
            images=image[None],
            variance=coadd.variance.array.copy()[None],
            weights=weights[None],
            psf=observedPsf,
            model_psf=scl.ImagePsf(model_psf[None]),
            convolution_mode="fft",
            bands=bands,
            bbox=utils.bboxToScarletBox(coadd.getBBox()),
        )
        return observation

    def _deconvolve(
        self,
        observation: scl.Observation,
        footprintImage: np.ndarray | None = None,
    ) -> tuple[scl.Image, list[float]]:
        """Deconvolve the observed image.

        The model maximizes the log-likelihood ``-0.5 * sum(residual**2)``
        by gradient ascent, or by FISTA if ``config.useFista`` is set.
        After each step all negative and non-finite pixels, and all pixels
        outside of the footprints, are set to zero.

        Parameters
        ----------
        observation :
            Scarlet lite Observation.
        footprintImage :
            Per-pixel mask matching ``observation.images.shape[1:]``.
            When supplied, the deconvolved model is multiplied by this
            mask after each iteration so the recovered footprints stay
            inside the input footprints.

        Returns
        -------
        model : `lsst.scarlet.lite.Image`
            The deconvolved image in scarlet's model frame.
        loss : `list` [`float`]
            The log-likelihood at each iteration.
        """
        band = observation.bands[0]
        yx0 = observation.bbox.origin
        dtype = observation.images.dtype
        setupStart = time.perf_counter()
        lipschitzRaw = _cellLipschitz(observation)
        if self.config.capDiffKernel:
            _capDiffKernel(observation)
        step = calculateUpdateStep(observation)
        setupTime = time.perf_counter() - setupStart

        def prox(image: np.ndarray) -> np.ndarray:
            """Zero the negative, non-finite and out-of-footprint pixels."""
            # ``nan_to_num`` replaces +inf with the largest finite float
            # unless it is told to use zero.
            projected = np.clip(np.nan_to_num(image, posinf=0, neginf=0), 0, None)
            if footprintImage is not None:
                projected = projected * footprintImage
            return projected

        if self.config.useZeroInit:
            x = np.zeros(observation.images.shape, dtype=dtype)
        else:
            x = observation.images.data.copy()

        if self.config.useFista:
            parameter = scl.FistaParameter(
                x,
                # The step may be an array, which has to be passed as a
                # function.
                step=lambda _x: step,
                grad=lambda input_grad, _x: input_grad,  # identity; update() needs a callable
                prox=prox,
            )
        else:
            parameter = None

        loss = []
        iterTime = []
        converged = False
        nStepHalved = 0
        for n in range(self.config.maxIter):
            iterStart = time.perf_counter()
            # cache=True reuses the FFT plan across iterations; the
            # image shape is stable inside the loop so this is a free
            # speedup at zero correctness cost.
            model = scl.Image(x, bands=(band,), yx0=yx0)
            residual = observation.images - observation.convolve(model, cache=True)
            if np.all(~np.isfinite(residual.data)):
                self.log.warning(f"Residual is non-finite at iteration {n}, stopping deconvolution")
                loss.append(-np.inf)
                iterTime.append(time.perf_counter() - iterStart)
                break
            # Pixels with zero weight do not contribute to the fit. The
            # gradient is not masked, so the model is still updated in those
            # pixels by the residual in their neighbors.
            residual.data[observation.weights.data == 0] = 0
            loss.append(-0.5 * np.nansum(residual.data**2))
            gradient = observation.convolve(residual, grad=True, cache=True)
            if parameter is not None:
                # ``update`` descends, so negate the gradient to ascend.
                # It also applies ``prox``.
                parameter.update(n, -np.nan_to_num(gradient.data))
                x = parameter.x
            else:
                # Multiplying by the float step promotes the model to
                # float64.
                x = prox(x + step * gradient.data).astype(dtype, copy=False)
                # Check for a diverging model. This is not done for FISTA,
                # which requires a constant step.
                if len(loss) > 1 and loss[-1] < loss[-2]:
                    step = step / 2
                    nStepHalved += 1
                    self.log.warning(
                        f"Loss increased at iteration {n}, decreasing scale to {float(np.max(step))}"
                    )

            iterTime.append(time.perf_counter() - iterStart)
            # Check for convergence
            if n > self.config.minIter and np.abs(loss[-1] - loss[-2]) < self.config.eRel * np.abs(loss[-1]):
                converged = True
                break

        model = scl.Image(x, bands=(band,), yx0=yx0)
        self._recordDiagnostics(
            observation,
            model,
            step=step,
            lipschitzRaw=lipschitzRaw,
            loss=loss,
            iterTime=iterTime,
            setupTime=setupTime,
            converged=converged,
            nStepHalved=nStepHalved,
        )
        return model, loss

    def _recordDiagnostics(
        self,
        observation: scl.Observation,
        model: scl.Image,
        step: float | np.ndarray,
        lipschitzRaw: list[float],
        loss: list[float],
        iterTime: list[float],
        setupTime: float,
        converged: bool,
        nStepHalved: int,
    ) -> None:
        """Add diagnostics of the deconvolution to the task metadata.

        The per-cell values are in the order of
        `ScarletStitchedPsf._cell_boxes`. For any other PSF the whole image
        is a single cell.

        Parameters
        ----------
        observation :
            Scarlet lite Observation that was deconvolved.
        model :
            The deconvolved image.
        step :
            The step at the end of the deconvolution.
        lipschitzRaw :
            The Lipschitz constant of each cell before the difference
            kernel was capped.
        loss :
            The log-likelihood at each iteration.
        iterTime :
            The time in seconds of each iteration.
        setupTime :
            The time in seconds to cap the kernel and calculate the step.
        converged :
            Whether the relative change in the loss was below
            ``config.eRel``.
        nStepHalved :
            The number of times that the step was halved.
        """
        kernel = observation.diff_kernel
        bbox = observation.bbox
        if isinstance(kernel, ScarletStitchedPsf):
            boxes = kernel._cell_boxes(bbox)
        else:
            boxes = [bbox]

        residual = (observation.images - observation.convolve(model, cache=True)).data[0]
        valid = observation.weights.data[0] > 0
        y0, x0 = bbox.origin

        def cellStats(box: scl.Box) -> tuple[float, float, float]:
            """Return the residual RMS, model sum and image sum of a cell."""
            (cy, cx), (height, width) = box.origin, box.shape
            slices = (slice(cy - y0, cy - y0 + height), slice(cx - x0, cx - x0 + width))
            cellValid = valid[slices]
            if not np.any(cellValid):
                return float("nan"), 0.0, 0.0
            return (
                float(np.sqrt(np.mean(residual[slices][cellValid] ** 2))),
                float(np.sum(model.data[0][slices], dtype=float)),
                float(np.sum(observation.images.data[0][slices][cellValid], dtype=float)),
            )

        stats = [cellStats(box) for box in boxes]
        stepArray = np.atleast_1d(step)
        modelData = model.data[0]
        # High frequency structure in the model, relative to its flux. This
        # increases if the model fits the noise.
        laplacian = (
            4 * modelData[1:-1, 1:-1]
            - modelData[:-2, 1:-1]
            - modelData[2:, 1:-1]
            - modelData[1:-1, :-2]
            - modelData[1:-1, 2:]
        )
        modelSum = float(np.sum(modelData, dtype=float))

        md = self.metadata
        md["nIter"] = len(loss)
        md["converged"] = converged
        md["nStepHalved"] = nStepHalved
        md["loss"] = [float(value) for value in loss]
        md["iterTime"] = [float(value) for value in iterTime]
        md["setupTime"] = float(setupTime)
        md["stepMin"] = float(np.min(stepArray))
        md["stepMedian"] = float(np.median(stepArray))
        md["stepMax"] = float(np.max(stepArray))
        md["cellLipschitzRaw"] = lipschitzRaw
        md["cellLipschitz"] = _cellLipschitz(observation)
        md["cellMinX"] = [int(box.origin[1]) for box in boxes]
        md["cellMinY"] = [int(box.origin[0]) for box in boxes]
        md["cellResidualRms"] = [value[0] for value in stats]
        md["cellModelSum"] = [value[1] for value in stats]
        md["cellImageSum"] = [value[2] for value in stats]
        md["residualRms"] = float(np.sqrt(np.mean(residual[valid] ** 2))) if np.any(valid) else float("nan")
        md["noiseRms"] = float(observation.noise_rms[0])
        md["nValid"] = int(np.sum(valid))
        md["validFraction"] = float(np.mean(valid))
        md["modelSum"] = modelSum
        md["imageSum"] = float(np.sum(observation.images.data[0][valid], dtype=float))
        md["modelMax"] = float(np.max(modelData))
        md["modelNonzeroFraction"] = float(np.mean(modelData > 0))
        md["modelLaplacianRatio"] = (
            float(np.sum(np.abs(laplacian), dtype=float) / modelSum) if modelSum > 0 else float("nan")
        )

    def _modelToExposure(
        self,
        model: np.ndarray,
        coadd: afwImage.Exposure,
        modelPsf: scl.ImagePsf,
    ) -> afwImage.Exposure:
        """Convert a deconvolved image array to an Exposure.

        The output exposure's mask is a deep copy of the input coadd's
        mask, and its variance plane is fresh and filled with ``inf``.
        Convolution-then-deconvolution alters the per-pixel noise
        covariance, so the input coadd's variance no longer describes
        the deconvolved pixel values; the infinite variance signals
        "no information about the noise here" and naturally zero-weights
        these pixels under any inverse-variance scheme. Downstream
        consumers that need a variance plane must supply their own.

        The PSF of the output exposure is the model PSF that the image was
        deconvolved to, not the PSF of the input coadd.

        Parameters
        ----------
        model :
            Deconvolved image array.
        coadd :
            Input coadd exposure; its image dtype, bbox, ``ExposureInfo``,
            and mask contents are reused.
        modelPsf :
            The model PSF, which is attached to the output exposure.
        """
        image = afwImage.Image(
            array=model,
            xy0=coadd.getBBox().getMin(),
            deep=False,
            dtype=coadd.image.array.dtype,
        )
        # Deep-copy the mask and build a fresh inf-filled variance so
        # the output exposure doesn't alias the input coadd's planes.
        # The variance is deliberately invalidated because the input's
        # variance does not describe the deconvolved pixel values.
        mask = coadd.mask.clone()
        variance = coadd.variance.Factory(coadd.variance.getBBox())
        variance.array[:] = np.inf
        maskedImage = afwImage.MaskedImage(
            image=image,
            mask=mask,
            variance=variance,
            dtype=coadd.image.array.dtype,
        )
        # Copy the ExposureInfo so that setting the PSF of the output does
        # not change the PSF of the input coadd.
        exposureInfo = afwImage.ExposureInfo(coadd.getInfo())
        exposure = afwImage.Exposure(
            maskedImage=maskedImage,
            exposureInfo=exposureInfo,
            dtype=coadd.image.array.dtype,
        )
        exposure.setPsf(scarletImagePsfToLsst(modelPsf))
        return exposure
