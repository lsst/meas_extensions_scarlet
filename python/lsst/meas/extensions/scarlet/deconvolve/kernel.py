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

"""Step size and difference kernel conditioning for deconvolution."""

__all__ = ["calculateUpdateStep"]

import lsst.scarlet.lite as scl
import numpy as np

from ..stitched_psf import ScarletStitchedPsf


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
