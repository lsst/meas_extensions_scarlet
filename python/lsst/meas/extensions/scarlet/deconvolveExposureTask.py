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

import lsst.afw.detection as afwDet
import lsst.afw.image as afwImage
import lsst.afw.table as afwTable
import lsst.pex.config as pexConfig
import lsst.pipe.base as pipeBase
import lsst.pipe.base.connectionTypes as cT
import lsst.scarlet.lite as scl
import numpy as np
from lsst.images import Image
from lsst.images.cells import CellCoadd, CellPointSpreadFunction
from deprecated.sphinx import deprecated

from . import convert, utils
from .deconvolve.diagnostics import _diagnostics
from .deconvolve.kernel import calculateUpdateStep  # noqa: F401
from .deconvolve.solver import _deconvolve

log = logging.getLogger(__name__)

__all__ = [
    "DeconvolveExposureTask",
    "DeconvolveExposureConfig",
    "DeconvolveExposureConnections",
]


@deprecated(
    reason=(
        "Use `calculateUpdateStep` instead, which calculates the step from "
        "the PSF. Will be removed after v31."
    ),
    version="v31.0",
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
            self.deconvolved = dataclasses.replace(self.deconvolved, storageClass="CellCoadd")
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
        doc="Maximum number of iterations. With FISTA and the default ``eRel`` "
        "the fit usually runs for all of them, so this sets the runtime of "
        "the task.",
        default=25,
    )
    minIter = pexConfig.Field[int](
        doc="Minimum number of iterations",
        default=5,
    )
    eRel = pexConfig.Field[float](
        doc="Relative change in the loss below which the fit stops. This "
        "only measures how fast the model is changing, not how good it is.",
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
                "lsst.images.cells.CellCoadd.  The useCellCoadd option will be ignored."
            ),
        },
        optional=False,
        default="legacy",
    )
    useStitchedPsf = pexConfig.Field[bool](
        doc="Whether to convolve each cell of a cell-based coadd with its own "
        "PSF. This is more accurate than using the PSF at the center of the "
        "image for every pixel, but each iteration takes about 40% longer. "
        "Ignored for a coadd whose PSF is not a ``StitchedPsf``.",
        default=True,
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
        "in the PSF and requires a smaller step, which leaves that cell "
        "less deconvolved than the others, or the whole image if the PSF "
        "at its center is the noisy one. A kernel with an amplitude of one "
        "(the most common case outside of crowded fields) is not changed.",
        default=True,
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
            an `lsst.images.cells.CellCoadd` if an
            `lsst.images.cells.CellCoadd` is provided).
        """
        futureInputImage = None
        if isinstance(coadd, CellCoadd):
            # For now we just convert the future CellCoadd into an Exposure for
            # the bulk of the work, and attach the result to a copy of the
            # CellCoadd at the end. Converting the internals to use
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

        if catalog is not None:
            footprintImage = afwDet.footprintsToNumpy(catalog, bbox=coadd.getBBox())
        else:
            footprintImage = None

        model, loss = self._deconvolve(observation, footprintImage=footprintImage)

        if futureInputImage is not None:
            deconvolved = self._modelToCellCoadd(model.data[0], futureInputImage, observation.model_psf)
        else:
            deconvolved = self._modelToExposure(model.data[0], coadd, observation.model_psf)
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
        return convert.buildObservation(
            modelPsf=scl.utils.integrated_circular_gaussian(sigma=self.config.modelPsfSigma),
            psfCenter=coadd.getBBox().getCenter(),
            mExposure=afwImage.MultibandExposure.fromExposures([band], [coadd]),
            badPixelMasks=self.config.badMask,
            # Every valid pixel has the same weight in the deconvolution.
            useWeights=False,
            convolutionType="fft",
            catalog=catalog,
            useStitchedPsf=self.config.useStitchedPsf,
        )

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
        result = _deconvolve(
            observation,
            maxIter=self.config.maxIter,
            minIter=self.config.minIter,
            eRel=self.config.eRel,
            useFista=self.config.useFista,
            useZeroInit=self.config.useZeroInit,
            capDiffKernel=self.config.capDiffKernel,
            footprintImage=footprintImage,
            log=self.log,
        )
        for key, value in _diagnostics(observation, result).items():
            self.metadata[key] = value
        return result.model, result.loss

    def _modelToExposure(
        self,
        model: np.ndarray,
        coadd: afwImage.Exposure,
        modelPsf: scl.ImagePsf,
    ) -> afwImage.Exposure:
        """Convert a deconvolved image array to an Exposure.

        The mask and variance of the output exposure are deep copies of
        the mask and variance of the input coadd.

        The variance is an approximation. Deconvolution changes the noise
        covariance of the pixels, so the variance of the coadd does not
        describe the deconvolved pixel values exactly. It is kept because
        the deconvolved image is convolved with a PSF when it is used, for
        example as a template for difference imaging, and the variance of
        the coadd is close enough for the result. This may be replaced by
        a variance that is propagated through the deconvolution in the future.

        The PSF of the output exposure is the model PSF that the image was
        deconvolved to, not the PSF of the input coadd.

        Parameters
        ----------
        model :
            Deconvolved image array.
        coadd :
            Input coadd exposure; its image dtype, bbox, ``ExposureInfo``,
            mask and variance are reused.
        modelPsf :
            The model PSF, which is attached to the output exposure.
        """
        image = afwImage.Image(
            array=model,
            xy0=coadd.getBBox().getMin(),
            deep=False,
            dtype=coadd.image.array.dtype,
        )
        # Deep-copy the mask and variance so the output exposure doesn't
        # alias the input coadd's planes.
        mask = coadd.mask.clone()
        variance = coadd.variance.clone()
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
        exposure.setPsf(convert.scarletImagePsfToLsst(modelPsf))
        return exposure

    def _modelToCellCoadd(
        self,
        model: np.ndarray,
        coadd: CellCoadd,
        modelPsf: scl.ImagePsf,
    ) -> CellCoadd:
        """Convert a deconvolved image array to a CellCoadd.

        Everything except for the image and the PSF is the same as the input
        coadd. This includes the variance, which is an approximation (see
        `_modelToExposure`), and the aperture corrections and noise
        realizations, which describe the coadd before it was deconvolved.

        Parameters
        ----------
        model :
            Deconvolved image array.
        coadd :
            Input coadd.
        modelPsf :
            The model PSF, which is used for every cell that has a PSF in the
            input coadd.

        Returns
        -------
        deconvolved :
            The deconvolved coadd.
        """
        bounds = coadd.psf.bounds
        kernel = modelPsf.data[0]
        # CellPointSpreadFunction requires NaN kernels for missing cells,
        # which cell_indices does not include.
        kernels = np.full(bounds.subgrid_size.as_tuple() + kernel.shape, np.nan, dtype=np.float64)
        for cell in bounds.cell_indices():
            index = cell - bounds.subgrid_start
            kernels[index.i, index.j] = kernel

        deconvolved = CellCoadd(
            Image(
                model.astype(coadd.image.array.dtype, copy=False),
                bbox=coadd.bbox,
                unit=coadd.unit,
                sky_projection=coadd.sky_projection,
            ),
            mask=coadd.mask.copy(),
            variance=coadd.variance.copy(),
            mask_fractions=coadd.mask_fractions,
            noise_realizations=coadd.noise_realizations,
            band=coadd.band,
            psf=CellPointSpreadFunction(kernels, bounds=bounds),
            aperture_corrections=coadd.aperture_corrections,
            # These properties raise AttributeError if the coadd has no value.
            patch=getattr(coadd, "patch", None),
            provenance=getattr(coadd, "provenance", None),
            backgrounds=coadd.backgrounds.copy(),
        )
        deconvolved.metadata = coadd.metadata
        return deconvolved
