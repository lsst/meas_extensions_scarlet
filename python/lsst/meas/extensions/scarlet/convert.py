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

"""Conversions between afw and scarlet lite data products."""

__all__ = [
    "scarletBoxToBBox",
    "bboxToScarletBox",
    "afwFootprintToScarlet",
    "scarletFootprintToAfw",
    "scarletModelToHeavy",
    "scarletFootprintsToPeakCatalog",
    "scarletImagePsfToLsst",
    "buildObservation",
]

from typing import Sequence

import lsst.afw.math as afwMath
import lsst.geom as geom
import lsst.meas.algorithms as measAlg
import lsst.scarlet.lite as scl
import numpy as np
from lsst.afw.detection import Footprint as afwFootprint
from lsst.afw.detection import HeavyFootprintF, PeakCatalog, makeHeavyFootprint
from lsst.afw.detection.multiband import MultibandFootprint
from lsst.afw.geom import SpanSet
from lsst.afw.image import Image as afwImage
from lsst.afw.image import ImageD, Mask, MaskedImage, MultibandExposure, MultibandImage
from lsst.afw.table import SourceCatalog
from lsst.cell_coadds import StitchedPsf
from lsst.pipe.base import NoWorkFound
from lsst.scarlet.lite.detect_pybind11 import Peak

from .stitched_psf import ScarletStitchedPsf
from .utils import (
    computeNearestPsfMultiBand,
    computePsfKernelImage,
    defaultBadPixelMasks,
    nonzeroBandSupport,
)


def scarletBoxToBBox(box: scl.Box, xy0: geom.Point2I = geom.Point2I()) -> geom.Box2I:
    """Convert a scarlet_lite Box into a Box2I.

    Parameters
    ----------
    box:
        The scarlet bounding box to convert.
    xy0:
        An additional offset to add to the scarlet box.
        This is common since scarlet sources have an origin of
        `(0,0)` at the lower left corner of the blend while
        the blend itself is likely to have an offset in the
        `Exposure`.

    Returns
    -------
    bbox:
        The converted bounding box.
    """
    xy0 = geom.Point2I(box.origin[-1] + xy0.x, box.origin[-2] + xy0.y)
    extent = geom.Extent2I(box.shape[-1], box.shape[-2])
    return geom.Box2I(xy0, extent)


def bboxToScarletBox(bbox: geom.Box2I, xy0: geom.Point2I = geom.Point2I()) -> scl.Box:
    """Convert a Box2I into a scarlet_lite Box.

    Parameters
    ----------
    bbox:
        The Box2I to convert into a scarlet `Box`.
    xy0:
        An overall offset to subtract from the `Box2I`.
        This is common in blends, where `xy0` is the minimum pixel
        location of the blend and `bbox` is the box containing
        a source in the blend.

    Returns
    -------
    box:
        A scarlet `Box` that is more useful for slicing image data
        as a numpy array.
    """
    origin = (bbox.getMinY() - xy0.y, bbox.getMinX() - xy0.x)
    return scl.Box((bbox.getHeight(), bbox.getWidth()), origin)


def afwFootprintToScarlet(footprint: afwFootprint, copyPeaks: bool = True):
    """Convert an afw Footprint into a scarlet lite Footprint.

    Parameters
    ----------
    footprint:
        The afw Footprint to convert.
    copyPeaks:
        Whether or not to copy the peaks from the afw Footprint.

    Returns
    -------
    scarletFootprint:
        The converted scarlet Footprint.
    """
    data = footprint.spans.asArray()
    afwBox = footprint.getBBox()
    bbox = bboxToScarletBox(afwBox)
    peaks = []
    if copyPeaks:
        for peak in footprint.peaks:
            newPeak = Peak(peak.getIy(), peak.getIx(), peak.getPeakValue())
            peaks.append(newPeak)
    bounds = scl.detect.bbox_to_bounds(bbox)
    return scl.detect.Footprint(data, peaks, bounds)


def scarletFootprintToAfw(footprint: scl.detect.Footprint, copyPeaks: bool = True) -> afwFootprint:
    """Convert a scarlet lite Footprint into an afw Footprint.

    Parameters
    ----------
    footprint:
        The scarlet Footprint to convert.
    copyPeaks:
        Whether or not to copy the peaks from the scarlet Footprint.

    Returns
    -------
    newFootprint:
        The converted afw Footprint.
    """
    xy0 = geom.Point2I(footprint.bbox.origin[1], footprint.bbox.origin[0])
    data = Mask(footprint.data.astype(np.int32), xy0=xy0)
    spans = SpanSet.fromMask(data)
    newFootprint = afwFootprint(spans)

    if copyPeaks:
        for peak in footprint.peaks:
            newFootprint.addPeak(peak.x, peak.y, peak.flux)
    return newFootprint


def scarletModelToHeavy(
    source: scl.Source,
    blend: scl.Blend,
    useFlux=False,
) -> HeavyFootprintF | MultibandFootprint:
    """Convert a scarlet_lite model to a `HeavyFootprintF`
    or `MultibandFootprint`.

    Parameters
    ----------
    source:
        The source to convert to a `HeavyFootprint`.
    blend:
        The `Blend` object that contains information about
        the observation, PSF, etc, used to convolve the
        scarlet model to the observed seeing in each band.
    useFlux:
        Whether or not to re-distribute the flux from the image
        to conserve flux.

    Returns
    -------
    heavy:
        The footprint (possibly multiband) containing the model for the source.
    """
    # We want to convolve the model with the observed PSF,
    # which means we need to grow the model box by the PSF to
    # account for all of the flux after convolution.

    # Get the PSF size and radii to grow the box
    py, px = blend.observation.psf.shape
    dh = py // 2
    dw = px // 2

    if useFlux:
        bbox = source.flux_weighted_image.bbox
    else:
        bbox = source.bbox.grow((dh, dw))
    # Only use the portion of the convolved model that fits in the image
    overlap = bbox & blend.observation.bbox
    # Load the full multiband model in the larger box
    if useFlux:
        # The flux weighted model is already convolved, so we just load it
        model = source.get_model(use_flux=True).project(bbox=overlap)
    else:
        model = source.get_model().project(bbox=overlap)
        # Convolve the model with the PSF in each band
        # Always use a real space convolution to limit artifacts
        model = blend.observation.convolve(model, mode="real")

    # Update xy0 with the origin of the sources box
    xy0 = geom.Point2I(model.yx0[-1], model.yx0[-2])
    # Create the spans for the footprint
    valid = nonzeroBandSupport(model.data)
    valid = Mask(valid.astype(np.int32), xy0=xy0)
    spans = SpanSet.fromMask(valid)

    # Create the MultibandHeavyFootprint and
    # add the location of the source to the peak catalog.
    foot = afwFootprint(spans)
    foot.addPeak(source.center[1], source.center[0], np.max(model.data))
    if model.n_bands == 1:
        image = afwImage(
            array=model.data[0], xy0=valid.getBBox().getMin(), dtype=model.dtype
        )
        maskedImage = MaskedImage(image, dtype=model.dtype)
        heavy = makeHeavyFootprint(foot, maskedImage)
    else:
        bands = model.bands
        model = MultibandImage(bands, model.data, valid.getBBox())
        heavy = MultibandFootprint.fromImages(bands, model, footprint=foot)
    return heavy


def scarletFootprintsToPeakCatalog(
    footprints: Sequence[scl.detect.Footprint],
) -> PeakCatalog:
    """Create a PeakCatalog from a list of scarlet footprints.

    This creates a dummy Footprint to add the peaks to,
    then extracts the peaks from the Footprint.
    It would be better to create a PeakCatalog directly,
    but currently that is not supported in afw.

    Parameters
    ----------
    footprints:
        A list of scarlet footprints.

    Returns
    -------
    peaks:
        A PeakCatalog containing all of the peaks in the footprints.
    """
    tempFootprint = afwFootprint()
    for footprint in footprints:
        for peak in footprint.peaks:
            tempFootprint.addPeak(peak.x, peak.y, peak.flux)
    return tempFootprint.peaks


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
    kernelImage = ImageD(np.ascontiguousarray(psf.data[0], dtype=np.float64))
    kernel = afwMath.FixedKernel(kernelImage)
    return measAlg.KernelPsf(kernel)


def buildObservation(
    modelPsf: np.ndarray,
    psfCenter: tuple[int, int] | geom.Point2I | geom.Point2D,
    mExposure: MultibandExposure,
    badPixelMasks: list[str] | None = None,
    footprint: afwFootprint = None,
    useWeights: bool = True,
    convolutionType: str = "real",
    catalog: SourceCatalog | None = None,
    useStitchedPsf: bool = False,
) -> scl.Observation:
    """Generate an Observation from a set of arguments.

    Make the generation and reconstruction of a scarlet model consistent
    by building an `Observation` from a set of arguments.

    Parameters
    ----------
    modelPsf :
        The 2D model of the PSF in the partially deconvolved space.
    psfCenter :
        The location `(x, y)` used as the center of the PSF.
    mExposure :
        The multi-band exposure that the model represents.
        If `mExposure` is `None` then no image, variance, or weights are
        attached to the observation.
    footprint :
        The footprint that is being fit.
        If `footprint` is `None` then the weights are not updated to mask
        out pixels not contained in the footprint.
    badPixelMasks :
        The keys from the bit mask plane used to mask out pixels
        during the fit.
        If `badPixelMasks` is `None` then the default values from
        `ScarletDeblendConfig.badMask` are used.
        Mask planes that are not defined in `mExposure` are ignored.
    useWeights :
        Whether or not fitting should use inverse variance weights to
        calculate the log-likelihood.
    convolutionType :
        The type of convolution to use (either "real" or "fft").
        When reconstructing an image it is advised to use "real" to avoid
        polluting the footprint with artifacts from the fft.
    catalog :
        A source catalog to use for PSFs that cannot be determined at
        the center of the image.
    useStitchedPsf :
        Whether to convolve each cell of a cell-based coadd with its own
        PSF, which is more accurate than using the PSF at ``psfCenter`` for
        every pixel but much slower. Ignored unless the PSF in every band is
        a ``StitchedPsf``.

    Returns
    -------
    observation:
        The observation constructed from the input parameters.
    """
    # Initialize the observed PSFs
    if not isinstance(psfCenter, geom.Point2D):
        psfCenter = geom.Point2D(*psfCenter)

    bandPsfs = {band: mExposure[band,].getPsf() for band in mExposure.bands}
    if useStitchedPsf and all(isinstance(psf, StitchedPsf) for psf in bandPsfs.values()):
        # A StitchedPsf can be evaluated anywhere in the coadd, so the
        # catalog is not needed to find a location with a valid PSF.
        observedPsf: scl.Psf = ScarletStitchedPsf.from_stitched_psf(
            bandPsfs, dtype=mExposure.image.array.dtype
        )
    else:
        if catalog is None:
            psfModels, mExposure = computePsfKernelImage(mExposure, psfCenter)
        else:
            psfModels, mExposure = computeNearestPsfMultiBand(mExposure, psfCenter, catalog)

        if psfModels is None:
            raise NoWorkFound("No valid PSF could be obtained for building the observation")
        observedPsf = scl.ImagePsf(psfModels, bands=tuple(mExposure.bands))

    # Use the inverse variance as the weights
    if useWeights:
        # Zero/NaN variance produces inf/NaN weights here; the next line
        # zeros them deliberately. Silence the spurious RuntimeWarnings
        # the division would otherwise emit on those pixels.
        with np.errstate(divide="ignore", invalid="ignore"):
            weights = 1 / mExposure.variance.array
        weights[~np.isfinite(weights)] = 0
    else:
        weights = np.ones_like(mExposure.image.array)

    # Mask out bad pixels
    if badPixelMasks is None:
        badPixelMasks = defaultBadPixelMasks
    # Some planes (e.g. INEXACT_PSF and REJECTED) are only defined by the
    # tasks that build coadds, and getPlaneBitMask raises if one is missing.
    maskPlanes = mExposure.mask.getMaskPlaneDict()
    badPixels = mExposure.mask.getPlaneBitMask([name for name in badPixelMasks if name in maskPlanes])
    mask = mExposure.mask.array & badPixels
    weights[mask > 0] = 0

    if footprint is not None:
        # Mask out the pixels outside the footprint
        weights *= footprint.spans.asArray()

    # Mask out non-finite pixels
    image = mExposure.image.array.copy()
    weights[~np.isfinite(image)] = 0
    image[~np.isfinite(image)] = 0

    return scl.Observation(
        images=image,
        variance=mExposure.variance.array,
        weights=weights,
        psf=observedPsf,
        model_psf=scl.ImagePsf(modelPsf[None, :, :]),
        convolution_mode=convolutionType,
        bands=mExposure.bands,
        bbox=bboxToScarletBox(mExposure.getBBox()),
    )
