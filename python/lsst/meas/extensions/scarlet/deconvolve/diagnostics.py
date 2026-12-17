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

"""Diagnostics of a deconvolution."""

__all__ = []

from typing import Any

import lsst.scarlet.lite as scl
import numpy as np

from ..stitched_psf import ScarletStitchedPsf
from .kernel import _cellLipschitz
from .solver import _DeconvolveResult


def _diagnostics(observation: scl.Observation, result: _DeconvolveResult) -> dict[str, Any]:
    """Calculate diagnostics of a deconvolution.

    The per-cell values are in the order of
    `ScarletStitchedPsf._cell_boxes`. For any other PSF the whole image
    is a single cell.

    Parameters
    ----------
    observation :
        Scarlet lite Observation that was deconvolved.
    result :
        The result of deconvolving ``observation``.

    Returns
    -------
    diagnostics : `dict` [`str`, `typing.Any`]
        The diagnostics, as values that can be stored in an
        `lsst.pipe.base.TaskMetadata`.
    """
    model = result.model
    loss = result.loss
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
    stepArray = np.atleast_1d(result.step)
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

    md: dict[str, Any] = {}
    md["nIter"] = len(loss)
    md["converged"] = result.converged
    md["nStepHalved"] = result.nStepHalved
    md["loss"] = [float(value) for value in loss]
    md["iterTime"] = [float(value) for value in result.iterTime]
    md["setupTime"] = float(result.setupTime)
    md["stepMin"] = float(np.min(stepArray))
    md["stepMedian"] = float(np.median(stepArray))
    md["stepMax"] = float(np.max(stepArray))
    md["cellLipschitzRaw"] = result.lipschitzRaw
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
    return md
