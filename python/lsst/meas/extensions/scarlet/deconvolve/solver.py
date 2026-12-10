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

"""Deconvolution of a scarlet lite observation."""

__all__ = []

import dataclasses
import logging
import time

import lsst.scarlet.lite as scl
import numpy as np

from .kernel import _capDiffKernel, _cellLipschitz, calculateUpdateStep

_LOG = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _DeconvolveResult:
    """The result of `_deconvolve`."""

    model: scl.Image
    """The deconvolved image in scarlet's model frame."""

    loss: list[float]
    """The log-likelihood at each iteration."""

    iterTime: list[float]
    """The time in seconds of each iteration."""

    setupTime: float
    """The time in seconds to cap the kernel and calculate the step."""

    converged: bool
    """Whether the relative change in the loss was below ``eRel``."""

    nStepHalved: int
    """The number of times that the step was halved."""

    step: float | np.ndarray
    """The step at the end of the deconvolution."""

    lipschitzRaw: list[float]
    """The Lipschitz constant of each cell before the difference kernel
    was capped.
    """


def _deconvolve(
    observation: scl.Observation,
    *,
    maxIter: int,
    minIter: int,
    eRel: float,
    useFista: bool,
    useZeroInit: bool,
    capDiffKernel: bool,
    footprintImage: np.ndarray | None = None,
    log: logging.Logger | logging.LoggerAdapter | None = None,
) -> _DeconvolveResult:
    """Deconvolve the observed image.

    The model maximizes the log-likelihood ``-0.5 * sum(residual**2)``
    by gradient ascent, or by FISTA if ``useFista`` is set.
    After each step all negative and non-finite pixels, and all pixels
    outside of the footprints, are set to zero.

    Parameters
    ----------
    observation :
        Scarlet lite Observation. Its ``diff_kernel`` is replaced if
        ``capDiffKernel`` is set.
    maxIter :
        Maximum number of iterations.
    minIter :
        Minimum number of iterations.
    eRel :
        Relative change in the loss below which the model has converged.
    useFista :
        Whether to use FISTA in place of gradient ascent. FISTA requires
        a constant step, so the step is not halved when the loss
        increases.
    useZeroInit :
        Whether to initialize the model with zeros in place of the
        observed image.
    capDiffKernel :
        Whether to limit the amplitude of the Fourier transform of the
        difference kernel to one.
    footprintImage :
        Per-pixel mask matching ``observation.images.shape[1:]``.
        When supplied, the deconvolved model is multiplied by this
        mask after each iteration so the recovered footprints stay
        inside the input footprints.
    log :
        Logger for warnings. The logger of this module is used by
        default.

    Returns
    -------
    result : `_DeconvolveResult`
        The deconvolved image and the record of the iterations.
    """
    if log is None:
        log = _LOG
    band = observation.bands[0]
    yx0 = observation.bbox.origin
    dtype = observation.images.dtype
    setupStart = time.perf_counter()
    lipschitzRaw = _cellLipschitz(observation)
    if capDiffKernel:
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

    if useZeroInit:
        x = np.zeros(observation.images.shape, dtype=dtype)
    else:
        x = observation.images.data.copy()

    if useFista:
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
    for n in range(maxIter):
        iterStart = time.perf_counter()
        # cache=True reuses the FFT plan across iterations; the
        # image shape is stable inside the loop so this is a free
        # speedup at zero correctness cost.
        model = scl.Image(x, bands=(band,), yx0=yx0)
        residual = observation.images - observation.convolve(model, cache=True)
        if np.all(~np.isfinite(residual.data)):
            log.warning(f"Residual is non-finite at iteration {n}, stopping deconvolution")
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
                log.warning(
                    f"Loss increased at iteration {n}, decreasing scale to {float(np.max(step))}"
                )

        iterTime.append(time.perf_counter() - iterStart)
        # Check for convergence
        if n > minIter and np.abs(loss[-1] - loss[-2]) < eRel * np.abs(loss[-1]):
            converged = True
            break

    return _DeconvolveResult(
        model=scl.Image(x, bands=(band,), yx0=yx0),
        loss=loss,
        iterTime=iterTime,
        setupTime=setupTime,
        converged=converged,
        nStepHalved=nStepHalved,
        step=step,
        lipschitzRaw=lipschitzRaw,
    )
