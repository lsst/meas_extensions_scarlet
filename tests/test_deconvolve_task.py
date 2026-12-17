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

"""Tests for ``DeconvolveExposureTask``.

Compares the per-band deconvolved exposures produced by the task
against the truth ``deconvolved`` image (the model rendered with the
narrow model PSF only). The two existing tests cover the default
``useFootprints=True`` path and the catalog-free
``useFootprints=False`` path; both consume the cached
``multi-blend`` scene from ``pipeline.py``.
"""

import tempfile
import unittest
import unittest.mock
import warnings

import lsst.afw.detection as afwDetection
import lsst.afw.geom as afwGeom
import lsst.afw.image as afwImage
import lsst.afw.table as afwTable
import lsst.daf.butler.tests as butlerTests
import lsst.geom as geom
from lsst.afw.detection import GaussianPsf
import lsst.meas.extensions.scarlet as mes
import lsst.scarlet.lite as scl
import lsst.utils.tests
import numpy as np
from lsst.meas.extensions.scarlet.deconvolve.kernel import _capKernelAmplitude
from lsst.meas.extensions.scarlet.deconvolveExposureTask import (
    DeconvolveExposureTask,
    calculateUpdateStep,
    calculate_update_step,
)
from lsst.meas.extensions.scarlet import ScarletStitchedPsf
from lsst.meas.extensions.scarlet.scarletDeblendTask import ScarletDeblendTask
from lsst.daf.butler import Butler
from lsst.images.cells import CellCoadd, CellIJ
from lsst.images.tests import assert_cell_coadds_equal
from lsst.pipe.base import NoWorkFound
from lsst.pipe.base.testUtils import makeQuantum, runTestQuantum
from lsst.skymap import Index2D

import pipeline
from scenes import SCENES
from utils import BadPsf, makeCellCoadd, makeStitchedPsf


class TestDeconvolveTask(lsst.utils.tests.TestCase):
    """Tests for ``DeconvolveExposureTask`` in
    ``lsst.meas.extensions.scarlet.deconvolveExposureTask``.

    Both tests run the deconvolve task on the cached ``multi-blend``
    scene and compare its output to the truth ``deconvolved`` image
    (the model convolved with the narrow model PSF only). The
    assertions ignore a 3×3 region around each source center because
    Sersic models have sharp peaks that the deconvolver does not
    recover bit-exactly.
    """

    def test_default_deconvolve(self):
        image = pipeline.build_image(SCENES["multi-blend"])
        detection = pipeline.detect(image)
        deconv = pipeline.deconvolve(detection)

        diff = image.deconvolved.data - deconv.mDeconvolved.image.array
        # Due to peakiness of Sersic models the center has a sharp peak,
        # so we ignore a 3x3 region around each source center
        for model in SCENES["multi-blend"].models:
            yc, xc = model.center
            for x in (-1, 0, 1):
                for y in (-1, 0, 1):
                    diff[:, yc+y, xc+x] = 0
        self.assertLess(np.max(diff), 20*np.std(image.noise))

        context = mes.scarletDeblendTask.ScarletDeblendContext.build(
            image.mCoadd,
            deconv.mDeconvolved,
            detection.catalog,
            ScarletDeblendTask.ConfigClass()
        )

        self.assertEqual(len(context.footprints), 4)

    def test_catalog_free_deconvolve(self):
        config = DeconvolveExposureTask.ConfigClass()
        config.useFootprints = False
        image = pipeline.build_image(SCENES["multi-blend"])
        detection = pipeline.detect(image)
        deconv = pipeline.deconvolve(detection, config=config)

        diff = image.deconvolved.data - deconv.mDeconvolved.image.array
        # Due to peakiness of Sersic models the center has a sharp peak,
        # so we ignore a 3x3 region around each source center
        for model in SCENES["multi-blend"].models:
            yc, xc = model.center
            for x in (-1, 0, 1):
                for y in (-1, 0, 1):
                    diff[:, yc+y, xc+x] = 0
        self.assertLess(np.max(diff), 20*np.std(image.noise))

    def test_deconvolve_one_isolated_psf(self):
        """Deconvolving a single isolated PSF source conserves flux.

        Integrated flux in a 5×5 box around the source center matches
        the truth within 2σ of expected sum-of-noise (≈ √25·σ) in
        every band. The deconvolver redistributes flux between
        adjacent pixels — per-pixel peak amplitude can drift by
        several σ — but the total flux over the source's support is
        preserved. See audit finding DC-1 for the per-pixel
        amplitude residual.
        """
        scene = SCENES["one_isolated_psf"]
        image = pipeline.build_image(scene)
        detection = pipeline.detect(image)
        deconv = pipeline.deconvolve(detection)

        # The truth image's ``yx0`` is the offset of the local array
        # within the scene's global coordinate frame, so model centers
        # must be translated before indexing into the array.
        yx0_y, yx0_x = image.deconvolved.yx0
        expected_noise = np.sqrt(25) * np.std(image.noise)
        for model in scene.models:
            yc, xc = model.center
            lyc, lxc = yc - yx0_y, xc - yx0_x
            box = (slice(None), slice(lyc - 2, lyc + 3), slice(lxc - 2, lxc + 3))
            truth_flux = image.deconvolved.data[box].sum(axis=(1, 2))
            recovered_flux = deconv.mDeconvolved.image.array[box].sum(axis=(1, 2))
            for b, band in enumerate(image.bands):
                self.assertLess(
                    abs(recovered_flux[b] - truth_flux[b]),
                    2 * expected_noise,
                    f"{band} band: flux not conserved "
                    f"(diff {recovered_flux[b] - truth_flux[b]:.4f}, "
                    f"limit {2 * expected_noise:.4f})",
                )

    def test_deconvolve_preserves_image_metadata(self):
        """Deconvolved output preserves bbox and WCS, and carries the
        model-frame PSF.

        For each band, the deconvolved exposure has the same bounding
        box as its input coadd and the same WCS (deconvolution is
        per-pixel, no geometric change). Its PSF is the scarlet model PSF
        that the image was deconvolved to, and the PSF of the input coadd
        is not changed.
        """
        image = pipeline.build_image(SCENES["multi-blend"])
        detection = pipeline.detect(image)
        deconv = pipeline.deconvolve(detection)

        model_psf = scl.utils.integrated_circular_gaussian(sigma=0.8)

        for band in image.bands:
            in_exp = image.mCoadd[band]
            out_exp = deconv.mDeconvolved[band]
            self.assertEqual(out_exp.getBBox(), in_exp.getBBox())
            self.assertEqual(out_exp.getWcs(), in_exp.getWcs())

            # The output PSF is the model-frame PSF, not the observed one.
            out_psf = out_exp.getPsf()
            self.assertIsNotNone(out_psf)
            np.testing.assert_array_almost_equal(
                out_psf.computeKernelImage(out_psf.getAveragePosition()).array,
                model_psf,
            )
            # The input coadd's observed PSF is left intact.
            in_psf = in_exp.getPsf()
            self.assertFalse(
                np.array_equal(
                    in_psf.computeKernelImage(in_psf.getAveragePosition()).array,
                    model_psf,
                )
            )

    def test_deconvolve_fista_and_zero_init_knobs(self):
        """Every combination of ``useFista`` and ``useZeroInit`` gives a
        valid model.

        The model must be finite, non-negative and zero outside of the
        footprints, and FISTA must reach a log-likelihood at least as high
        as gradient ascent.
        """
        image = pipeline.build_image(SCENES["multi-blend"])
        detection = pipeline.detect(image)
        band = image.bands[0]
        coadd = image.mCoadd[band]

        bbox = coadd.getBBox()
        width, height = bbox.getDimensions()
        x0, y0 = bbox.getMin()
        footprintImage = afwDetection.footprintsToNumpy(
            detection.catalog, shape=(height, width), xy0=(x0, y0)
        )

        losses = {}
        for useFista in (False, True):
            for useZeroInit in (False, True):
                config = DeconvolveExposureTask.ConfigClass()
                config.useFista = useFista
                config.useZeroInit = useZeroInit
                task = DeconvolveExposureTask(config=config)
                observation = task._buildObservation(coadd, detection.catalog, band)
                model, loss = task._deconvolve(observation, footprintImage=footprintImage)

                self.assertTrue(np.all(np.isfinite(model.data)))
                # The non-negativity proximal operator holds.
                self.assertGreaterEqual(model.data.min(), 0)
                # Flux only lives inside the input footprints.
                self.assertTrue(np.all(model.data[0][footprintImage == 0] == 0))
                losses[(useFista, useZeroInit)] = loss[-1]

        for useZeroInit in (False, True):
            self.assertGreaterEqual(
                losses[(True, useZeroInit)],
                losses[(False, useZeroInit)] - 1e-6,
            )

    def test_deconvolve_zero_init_starts_from_zero(self):
        """``useZeroInit`` changes the model after a single iteration."""
        image = pipeline.build_image(SCENES["multi-blend"])
        detection = pipeline.detect(image)
        band = image.bands[0]
        coadd = image.mCoadd[band]

        models = {}
        for useZeroInit in (False, True):
            config = DeconvolveExposureTask.ConfigClass()
            config.maxIter = 1
            config.minIter = 0
            config.useZeroInit = useZeroInit
            task = DeconvolveExposureTask(config=config)
            observation = task._buildObservation(coadd, detection.catalog, band)
            model, _ = task._deconvolve(observation)
            models[useZeroInit] = model.data

        self.assertFalse(np.allclose(models[True], models[False]))

    def test_deconvolve_breaks_on_nonfinite_residual(self):
        """The deconvolution loop stops early when every residual
        pixel is non-finite rather than running every iteration to
        ``maxIter`` on meaningless data.

        The original loop computed ``loss = -0.5 * np.sum(residual**2)``
        with no NaN guard, so a single NaN in ``residual`` poisoned
        every subsequent ``loss`` entry; both the convergence test
        ``np.abs(loss[-1] - loss[-2]) < eRel * np.abs(loss[-1])`` and
        the divergence test ``loss[-1] < loss[-2]`` return ``False``
        for NaN, so neither convergence nor step-halving triggered
        and the loop ran to ``maxIter`` on garbage. The fix moves to
        ``np.nansum`` for partial-NaN robustness and breaks the loop
        when ``residual`` is entirely non-finite.

        The production ``_buildObservation`` sanitizes both
        ``images`` and ``weights``, so this test bypasses it and
        constructs an ``scl.Observation`` with all-NaN images
        directly. It stands in for any mid-iteration scenario where
        ``convolve`` produces NaN everywhere (numerical artifacts,
        degenerate PSF). Regression test for finding C-11 of the
        ``audits/audit-2026-05-05.md`` audit.
        """
        config = DeconvolveExposureTask.ConfigClass()
        config.maxIter = 20
        config.minIter = 0
        task = DeconvolveExposureTask(config=config)

        shape = (1, 8, 8)
        psf = scl.utils.integrated_circular_gaussian(sigma=0.8).astype(
            np.float32
        )
        observation = scl.Observation(
            images=np.full(shape, np.nan, dtype=np.float32),
            variance=np.ones(shape, dtype=np.float32),
            weights=np.ones(shape, dtype=np.float32),
            psf=scl.ImagePsf(psf[None], bands=("dummy",)),
            model_psf=scl.ImagePsf(psf[None]),
            bands=("dummy",),
            convolution_mode="fft",
        )

        _, loss = task._deconvolve(observation)

        self.assertLess(len(loss), config.maxIter)
        self.assertFalse(np.isfinite(loss[-1]))

    def test_calculate_update_step_lipschitz(self):
        """``calculateUpdateStep`` returns ``safety / L``.

        When the observed PSF equals the model PSF the difference kernel
        is a delta function, so ``L = 1`` and the step is ``safety``.
        """
        shape = (1, 32, 32)
        psf = scl.utils.integrated_circular_gaussian(sigma=0.8).astype(np.float32)
        observation = scl.Observation(
            images=np.ones(shape, dtype=np.float32),
            variance=np.ones(shape, dtype=np.float32),
            weights=np.ones(shape, dtype=np.float32),
            psf=scl.ImagePsf(psf[None]),
            model_psf=scl.ImagePsf(psf[None]),
            bands=("dummy",),
            convolution_mode="fft",
        )

        step = calculateUpdateStep(observation)
        self.assertAlmostEqual(step, 1.0, places=5)
        self.assertTrue(np.isfinite(step))
        self.assertAlmostEqual(calculateUpdateStep(observation, safety=0.5), 0.5, places=5)

    def test_calculate_update_step_default_when_no_kernel(self):
        """``calculateUpdateStep`` returns ``safety`` when there is no
        difference kernel.

        Without PSF matching the forward operator is the identity, so
        ``L = 1``.
        """
        observation = unittest.mock.Mock(diff_kernel=None)
        self.assertEqual(calculateUpdateStep(observation), 1.0)
        self.assertEqual(calculateUpdateStep(observation, safety=0.25), 0.25)

    def _makeNoisyCellObservation(self):
        """Build an observation with a stitched PSF that has one noisy cell.

        The difference kernel of the noisy cell amplifies the high
        frequencies, so its Lipschitz constant is much greater than one.
        The cell is not at the center of the observation.

        Returns
        -------
        observation : `lsst.scarlet.lite.Observation`
            The observation, with a point source in each cell.
        noisy : `tuple` [`slice`, `slice`]
            The ``(y, x)`` slices of the noisy cell.
        """
        cell, grid = 30, 3
        size = cell * grid
        rng = np.random.RandomState(7)
        stitched = makeStitchedPsf(sigma=1.5, cell=cell, grid=grid, kernel=15)
        noisyIndex = Index2D(x=0, y=0)
        noisyImage = stitched.images[noisyIndex].clone()
        noisyImage.array[:] += 1e-3 * rng.randn(*noisyImage.array.shape)
        noisyImage.array[:] /= noisyImage.array.sum()
        stitched.images[noisyIndex] = noisyImage

        truth = np.zeros((1, size, size), dtype=np.float32)
        truth[0, cell // 2::cell, cell // 2::cell] = 100
        psf = ScarletStitchedPsf.from_stitched_psf({"g": stitched})
        modelPsf = scl.utils.integrated_circular_gaussian(sigma=0.8).astype(np.float32)
        bbox = scl.Box((size, size))
        images = psf.convolve(scl.Image(truth, bands=("g",), yx0=bbox.origin)).data
        images = images + 0.1 * rng.randn(*images.shape).astype(np.float32)
        observation = scl.Observation(
            images=images,
            variance=np.ones_like(images),
            weights=np.ones_like(images),
            psf=psf,
            model_psf=scl.ImagePsf(modelPsf[None]),
            bands=("g",),
            convolution_mode="fft",
            bbox=bbox,
        )
        return observation, (slice(0, cell), slice(0, cell))

    def test_calculate_update_step_stitched(self):
        """The step of a stitched PSF is an image that is only small near
        the cell that requires a small step.
        """
        observation, noisy = self._makeNoisyCellObservation()
        step = calculateUpdateStep(observation)
        self.assertEqual(step.shape, observation.images.shape)
        self.assertEqual(step.dtype, observation.images.dtype)
        self.assertLess(float(step.min()), 0.5)
        np.testing.assert_allclose(step[0][noisy], step.min(), rtol=1e-5)
        # The far corner is not in the halo of the noisy cell.
        self.assertAlmostEqual(float(step[0, -1, -1]), 1.0, places=3)
        self.assertAlmostEqual(float(calculateUpdateStep(observation, safety=0.5).max()), 0.5, places=3)

    def test_deconvolve_stitched_psf_noisy_cell(self):
        """FISTA and gradient ascent both converge when one cell of the
        stitched PSF needs a much smaller step than the others.
        """
        observation, _ = self._makeNoisyCellObservation()
        initialLoss = -0.5 * float(np.sum(observation.images.data**2))
        for useFista in (True, False):
            with self.subTest(useFista=useFista):
                config = DeconvolveExposureTask.ConfigClass()
                config.useFista = useFista
                config.minIter = 50
                config.maxIter = 50
                task = DeconvolveExposureTask(config=config)
                model, loss = task._deconvolve(observation)
                self.assertTrue(np.all(np.isfinite(model.data)))
                self.assertEqual(model.data.dtype, observation.images.dtype)
                self.assertGreater(loss[-1], initialLoss)
                self.assertGreater(loss[-1], loss[0])
                self.assertLess(model.data.max(), 10 * observation.images.data.max())

    def test_cap_kernel_amplitude(self):
        """The amplitude of a capped kernel is closer to one, and a kernel
        that does not need to be capped is returned unchanged.
        """
        def lipschitz(kernel):
            return float(np.max(np.abs(np.fft.rfft2(kernel, s=(128, 128))) ** 2))

        observation, _ = self._makeNoisyCellObservation()
        images = observation.diff_kernel.images
        noisy = images[Index2D(x=0, y=0)].data
        self.assertGreater(lipschitz(noisy), 10)
        capped = _capKernelAmplitude(noisy)
        self.assertEqual(capped.shape, noisy.shape)
        self.assertEqual(capped.dtype, noisy.dtype)
        self.assertLess(lipschitz(capped), 2)
        self.assertAlmostEqual(float(capped.sum()), float(noisy.sum()), places=2)

        clean = images[Index2D(x=2, y=2)].data
        self.assertIs(_capKernelAmplitude(clean), clean)

    def test_deconvolve_cap_diff_kernel(self):
        """With ``capDiffKernel`` the step is close to one in every cell,
        and the diagnostics are added to the task metadata.
        """
        observation, _ = self._makeNoisyCellObservation()
        nCells = len(observation.diff_kernel.images)
        config = DeconvolveExposureTask.ConfigClass()
        config.capDiffKernel = True
        config.minIter = 20
        config.maxIter = 20
        task = DeconvolveExposureTask(config=config)
        model, loss = task._deconvolve(observation)
        self.assertTrue(np.all(np.isfinite(model.data)))

        md = task.metadata
        self.assertEqual(md["nIter"], 20)
        self.assertFalse(md["converged"])
        self.assertEqual(md.getArray("loss"), [float(value) for value in loss])
        self.assertEqual(len(md.getArray("iterTime")), 20)
        self.assertGreater(md["stepMin"], 0.5)
        raw = md.getArray("cellLipschitzRaw")
        used = md.getArray("cellLipschitz")
        self.assertEqual(len(raw), nCells)
        self.assertGreater(max(raw), 10)
        self.assertLess(max(used), 2)
        for key in ("cellMinX", "cellMinY", "cellResidualRms", "cellModelSum", "cellImageSum"):
            self.assertEqual(len(md.getArray(key)), nCells)
        self.assertTrue(np.isfinite(md["residualRms"]))
        self.assertGreater(md["modelSum"], 0)
        # The metadata has to be serializable.
        restored = type(md).model_validate_json(md.model_dump_json())
        self.assertEqual(restored.getArray("loss"), md.getArray("loss"))

    def test_deconvolve_diagnostics_image_psf(self):
        """Without a stitched PSF the whole image is a single cell."""
        shape = (1, 32, 32)
        rng = np.random.RandomState(3)
        images = rng.rand(*shape).astype(np.float32)
        psf = scl.utils.integrated_circular_gaussian(sigma=1.5).astype(np.float32)
        modelPsf = scl.utils.integrated_circular_gaussian(sigma=0.8).astype(np.float32)
        observation = scl.Observation(
            images=images,
            variance=np.ones_like(images),
            weights=np.ones_like(images),
            psf=scl.ImagePsf(psf[None]),
            model_psf=scl.ImagePsf(modelPsf[None]),
            bands=("dummy",),
            convolution_mode="fft",
        )
        task = DeconvolveExposureTask()
        _, loss = task._deconvolve(observation)
        md = task.metadata
        self.assertEqual(md["nIter"], len(loss))
        self.assertEqual(len(md.getArray("cellLipschitz")), 1)
        self.assertEqual(md["stepMin"], md["stepMax"])
        self.assertEqual(md.getArray("cellResidualRms"), [md["residualRms"]])

    def test_calculate_update_step_legacy_excludes_masked_pixels(self):
        """The legacy ``calculate_update_step`` divides by the count of
        unmasked pixels rather than the full image size.

        The sparsity is the fraction of pixels with non-zero weight that
        have signal. Dividing by the full image size would shrink the
        sparsity, and so the step, for a heavily masked image such as one
        at the edge of a tract.

        Two observations are built that differ only in their weight
        plane: ``full`` has weights ``1`` everywhere; ``half`` masks
        the bottom half of the image (which contains no signal). A
        signal-amplitude/noise pair is chosen so the resulting scale
        does not saturate at the ``1.0`` cap. The masked observation
        yields a step that is twice as large, because the number of valid
        pixels halves while the number of signal pixels is unchanged.

        Regression test for finding DC-8 of the
        ``audits/audit-2026-05-05.md`` audit.
        """
        shape = (1, 32, 32)
        noise = 1.0
        image = np.zeros(shape, dtype=np.float32)
        # 16-pixel signal block in the top-left; amplitude tuned so
        # ``scale = sparsity * sqrt(snr) / 0.1`` lands well below 1.0
        # in the unmasked case.
        image[0, :4, :4] = 5.0
        variance = np.full(shape, noise**2, dtype=np.float32)
        psf = scl.utils.integrated_circular_gaussian(sigma=0.8).astype(np.float32)

        full_weights = np.ones(shape, dtype=np.float32)
        half_weights = np.ones(shape, dtype=np.float32)
        half_weights[:, 16:, :] = 0

        def _make_obs(weights):
            return scl.Observation(
                images=image,
                variance=variance,
                weights=weights,
                psf=scl.ImagePsf(psf[None]),
                model_psf=scl.ImagePsf(psf[None]),
                bands=("dummy",),
                convolution_mode="fft",
            )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            step_full = calculate_update_step(_make_obs(full_weights))
            step_half = calculate_update_step(_make_obs(half_weights))

        self.assertLess(step_full, 1.0)
        self.assertGreater(step_half, step_full)
        # The signal count is preserved across both observations and
        # the masked denominator is exactly half the full denominator,
        # so the masked step should be ~2× larger when neither caps.
        self.assertAlmostEqual(step_half / step_full, 2.0, places=5)

    def test_calculate_update_step_deprecation(self):
        """``calculate_update_step`` is deprecated and uses the legacy
        algorithm.

        It must emit a single ``FutureWarning`` that names
        ``calculateUpdateStep``, and return the legacy scale, which differs
        from the step returned by ``calculateUpdateStep``.

        Regression test for finding DC-10 of the
        ``audits/audit-2026-05-05.md`` audit.
        """
        shape = (1, 32, 32)
        image = np.zeros(shape, dtype=np.float32)
        # Add signal so that the legacy scale is between ``min_scale`` and
        # the cap of ``1.0``.
        image[0, :4, :4] = 5.0
        psf = scl.utils.integrated_circular_gaussian(sigma=0.8).astype(np.float32)
        observation = scl.Observation(
            images=image,
            variance=np.ones(shape, dtype=np.float32),
            weights=np.ones(shape, dtype=np.float32),
            psf=scl.ImagePsf(psf[None]),
            model_psf=scl.ImagePsf(psf[None]),
            bands=("dummy",),
            convolution_mode="fft",
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            legacy = calculate_update_step(observation)

        deprecation_warnings = [
            w for w in caught if issubclass(w.category, FutureWarning)
        ]
        self.assertEqual(len(deprecation_warnings), 1)
        self.assertIn("calculateUpdateStep", str(deprecation_warnings[0].message))

        self.assertTrue(np.isfinite(legacy))
        self.assertGreater(legacy, 0.01)
        self.assertLess(legacy, 1.0)
        self.assertNotAlmostEqual(legacy, calculateUpdateStep(observation))

    def test_model_to_exposure_decouples_mask_and_variance(self):
        """``_modelToExposure`` copies the mask and variance of the input
        coadd.

        The output has the mask bits and the variance of the coadd, and
        changing them in the output does not change the coadd.
        """
        bbox = geom.Box2I(geom.Point2I(0, 0), geom.Extent2I(16, 16))
        coadd = afwImage.ExposureF(bbox)
        coadd.image.array[:] = 1.0
        coadd.variance.array[:] = 5.0
        edge_bit = coadd.mask.getPlaneBitMask("EDGE")
        coadd.mask.array[0, 0] = edge_bit

        # The PSF of the input coadd must not be changed.
        coadd.setPsf(GaussianPsf(15, 15, 1.0))

        task = DeconvolveExposureTask()
        model = np.full((16, 16), 2.0, dtype=coadd.image.array.dtype)
        modelPsf = scl.ImagePsf(
            scl.utils.integrated_circular_gaussian(sigma=0.8)[None]
        )
        out = task._modelToExposure(model, coadd, modelPsf)

        # Pre-existing mask bits survive the copy.
        self.assertTrue(out.mask.array[0, 0] & edge_bit != 0)
        np.testing.assert_array_equal(out.variance.array, coadd.variance.array)

        # The output has the model PSF.
        outPsf = out.getPsf()
        self.assertIsNotNone(outPsf)
        np.testing.assert_array_almost_equal(
            outPsf.computeKernelImage(outPsf.getAveragePosition()).array,
            modelPsf.data[0],
        )

        # Mutating the output mask/variance does not affect the input.
        out.mask.array[5, 5] |= edge_bit
        out.variance.array[5, 5] = 999.0
        self.assertEqual(coadd.mask.array[5, 5], 0)
        self.assertEqual(coadd.variance.array[5, 5], 5.0)
        self.assertEqual(coadd.getPsf().getSigma(), 1.0)

    def test_build_observation_stitched_psf(self):
        """The default config builds a stitched observation for a coadd with
        a ``StitchedPsf``.

        A coadd with any other PSF builds an ``ImagePsf``.
        """
        cell, grid = 15, 2
        size = cell * grid
        bbox = geom.Box2I(geom.Point2I(0, 0), geom.Extent2I(size, size))
        coadd = afwImage.ExposureF(bbox)
        rng = np.random.RandomState(5)
        coadd.image.array[:] = rng.rand(size, size).astype(np.float32)
        coadd.variance.array[:] = 1.0

        task = DeconvolveExposureTask()

        coadd.setPsf(makeStitchedPsf(sigma=1.2, cell=cell, grid=grid))
        observation = task._buildObservation(coadd, catalog=None, band="g")
        self.assertIsInstance(observation.psf, ScarletStitchedPsf)
        self.assertIsInstance(observation.diff_kernel, ScarletStitchedPsf)
        self.assertEqual(observation.psf.dtype, coadd.image.array.dtype)

        coadd.setPsf(GaussianPsf(11, 11, 1.2))
        flat = task._buildObservation(coadd, catalog=None, band="g")
        self.assertIsInstance(flat.psf, scl.ImagePsf)

    def test_build_observation_undefined_mask_plane(self):
        """Mask planes that the coadd does not define are ignored, and the
        defined planes still give their pixels zero weight.
        """
        bbox = geom.Box2I(geom.Point2I(0, 0), geom.Extent2I(30, 30))
        coadd = afwImage.ExposureF(bbox)
        coadd.variance.array[:] = 1.0
        coadd.setPsf(GaussianPsf(11, 11, 1.2))
        coadd.mask.array[3, 4] = coadd.mask.getPlaneBitMask("BAD")
        expected = np.ones((1, 30, 30))
        expected[0, 3, 4] = 0

        undefined = "UNDEFINED_PLANE"
        self.assertNotIn(undefined, coadd.mask.getMaskPlaneDict())
        for badMask, weights in (
            ([undefined, "BAD"], expected),
            ([undefined], np.ones((1, 30, 30))),
        ):
            with self.subTest(badMask=badMask):
                config = DeconvolveExposureTask.ConfigClass()
                config.badMask = badMask
                task = DeconvolveExposureTask(config=config)
                observation = task._buildObservation(coadd, catalog=None, band="g")
                np.testing.assert_array_equal(observation.weights.data, weights)

    def _makeBadPsfCoadd(self):
        """Make a coadd with a PSF that is only valid at ``(5, 6)``."""
        bbox = geom.Box2I(geom.Point2I(0, 0), geom.Extent2I(30, 30))
        coadd = afwImage.ExposureF(bbox)
        coadd.variance.array[:] = 1.0
        psf = GaussianPsf(11, 11, 1.2)
        coadd.setPsf(BadPsf(geom.Point2D(5, 6), psf))
        return coadd, psf

    def test_build_observation_no_valid_psf(self):
        """There is no work to do if the PSF cannot be evaluated."""
        coadd, _ = self._makeBadPsfCoadd()
        task = DeconvolveExposureTask()
        with self.assertRaises(NoWorkFound):
            task._buildObservation(coadd, catalog=None, band="g")

    def test_build_observation_psf_fallback_any_band(self):
        """The PSF is evaluated at the nearest peak of the catalog, even if
        that peak was not detected in the band of the coadd.
        """
        coadd, psf = self._makeBadPsfCoadd()
        schema = afwTable.SourceTable.makeMinimalSchema()
        peakSchema = afwDetection.PeakTable.makeMinimalSchema()
        for band in "gr":
            schema.addField(f"merge_footprint_{band}", type="Flag")
            peakSchema.addField(f"merge_peak_{band}", type="Flag")
        catalog = afwTable.SourceCatalog(afwTable.SourceTable.make(schema))
        src = catalog.addNew()
        footprint = afwDetection.Footprint(afwGeom.SpanSet(), peakSchema)
        footprint.addPeak(5, 6, 1.0)
        footprint.peaks["merge_peak_r"] = True
        src.setFootprint(footprint)
        src["merge_footprint_r"] = True

        task = DeconvolveExposureTask()
        observation = task._buildObservation(coadd, catalog=catalog, band="g")
        expected = psf.computeKernelImage(geom.Point2D(5, 6)).array
        np.testing.assert_array_almost_equal(observation.psf.data[0], expected)

    def test_build_observation_stitched_psf_disabled(self):
        """Without ``useStitchedPsf``, a coadd with a ``StitchedPsf`` builds
        an ``ImagePsf``.
        """
        cell, grid = 15, 2
        size = cell * grid
        bbox = geom.Box2I(geom.Point2I(0, 0), geom.Extent2I(size, size))
        coadd = afwImage.ExposureF(bbox)
        rng = np.random.RandomState(5)
        coadd.image.array[:] = rng.rand(size, size).astype(np.float32)
        coadd.variance.array[:] = 1.0
        coadd.setPsf(makeStitchedPsf(sigma=1.2, cell=cell, grid=grid))

        config = DeconvolveExposureTask.ConfigClass()
        config.useStitchedPsf = False
        task = DeconvolveExposureTask(config=config)
        observation = task._buildObservation(coadd, catalog=None, band="g")
        self.assertIsInstance(observation.psf, scl.ImagePsf)
        self.assertNotIsInstance(observation.psf, ScarletStitchedPsf)

    def test_model_psf_sigma_config(self):
        """``modelPsfSigma`` controls the model-frame PSF width.

        It sets both the model PSF of the observation and the PSF of the
        deconvolved exposure.
        """
        bbox = geom.Box2I(geom.Point2I(0, 0), geom.Extent2I(16, 16))
        coadd = afwImage.ExposureF(bbox)
        coadd.image.array[:] = 0.0
        coadd.image.array[8, 8] = 100.0
        coadd.variance.array[:] = 1.0
        coadd.setPsf(GaussianPsf(15, 15, 1.0))

        # The default is sigma=0.8.
        default = DeconvolveExposureTask()
        observation = default._buildObservation(coadd, catalog=None, band="g")
        np.testing.assert_array_almost_equal(
            observation.model_psf.data[0],
            scl.utils.integrated_circular_gaussian(sigma=0.8),
        )

        config = DeconvolveExposureTask.ConfigClass()
        config.modelPsfSigma = 1.5
        task = DeconvolveExposureTask(config=config)
        observation = task._buildObservation(coadd, catalog=None, band="g")
        expected = scl.utils.integrated_circular_gaussian(sigma=1.5)
        np.testing.assert_array_almost_equal(observation.model_psf.data[0], expected)

        result = task.run(coadd, catalog=None, band="g")
        outPsf = result.deconvolved.getPsf()
        np.testing.assert_array_almost_equal(
            outPsf.computeKernelImage(outPsf.getAveragePosition()).array,
            expected,
        )

    def test_deconvolve_stitched_psf_end_to_end(self):
        """``run`` deconvolves a cell-coadd (stitched-PSF) exposure.

        The model must be finite and have the bounding box of the input.
        """
        cell, grid = 15, 2
        size = cell * grid
        bbox = geom.Box2I(geom.Point2I(0, 0), geom.Extent2I(size, size))
        coadd = afwImage.ExposureF(bbox)
        # A single bright source so the deconvolver has signal to recover.
        coadd.image.array[:] = 0.0
        coadd.image.array[size // 2, size // 2] = 100.0
        coadd.variance.array[:] = 1.0
        coadd.setPsf(makeStitchedPsf(sigma=1.4, cell=cell, grid=grid))

        config = DeconvolveExposureTask.ConfigClass()
        config.useStitchedPsf = True
        task = DeconvolveExposureTask(config=config)
        result = task.run(coadd, catalog=None, band="g")

        self.assertEqual(result.deconvolved.getBBox(), bbox)
        self.assertTrue(np.all(np.isfinite(result.deconvolved.image.array)))
        self.assertGreater(result.deconvolved.image.array[size // 2, size // 2], 0)

    def _checkDeconvolvedCellCoadd(self, deconvolved, coadd):
        """Check that only the image and the PSF of ``coadd`` changed."""
        self.assertIsInstance(deconvolved, CellCoadd)
        self.assertEqual(deconvolved.bbox, coadd.bbox)
        self.assertEqual(deconvolved.unit, coadd.unit)
        self.assertEqual(deconvolved.image.array.dtype, coadd.image.array.dtype)
        self.assertTrue(np.all(np.isfinite(deconvolved.image.array)))
        self.assertFalse(np.array_equal(deconvolved.image.array, coadd.image.array))

        modelPsf = scl.utils.integrated_circular_gaussian(sigma=0.8)
        self.assertEqual(deconvolved.psf.bounds, coadd.psf.bounds)
        self.assertNotIn(CellIJ(i=1, j=1), list(deconvolved.psf.bounds.cell_indices()))
        for cell in coadd.psf.bounds.cell_indices():
            np.testing.assert_array_almost_equal(deconvolved.psf[cell].array, modelPsf)

        # Everything else is compared by giving the output the image and PSF
        # of the input.
        expected = CellCoadd(
            coadd.image,
            mask=deconvolved.mask,
            variance=deconvolved.variance,
            mask_fractions=deconvolved.mask_fractions,
            noise_realizations=deconvolved.noise_realizations,
            sky_projection=deconvolved.sky_projection,
            band=deconvolved.band,
            psf=coadd.psf,
            aperture_corrections=deconvolved.aperture_corrections,
            patch=deconvolved.patch,
            provenance=deconvolved.provenance,
            backgrounds=deconvolved.backgrounds,
        )
        expected.metadata = deconvolved.metadata
        assert_cell_coadds_equal(expected, coadd)
        self.assertEqual(list(deconvolved.mask_fractions), ["REJECTED"])
        self.assertEqual(len(deconvolved.noise_realizations), 1)
        self.assertEqual(list(deconvolved.aperture_corrections), ["base_PsfFlux"])
        for name in ("inputs", "contributions"):
            table = getattr(deconvolved.provenance, name)
            expectedTable = getattr(coadd.provenance, name)
            self.assertEqual(set(table.colnames), set(expectedTable.colnames))
            for column in ("instrument", "visit", "detector"):
                self.assertEqual(list(table[column]), list(expectedTable[column]))

    def test_deconvolve_cell_coadd(self):
        """``run`` returns a ``CellCoadd`` for a ``CellCoadd`` and does not
        change the input.
        """
        coadd = makeCellCoadd()
        original = coadd.copy()
        deconvolved = DeconvolveExposureTask().run(coadd, catalog=None, band="r").deconvolved
        self._checkDeconvolvedCellCoadd(deconvolved, coadd)

        deconvolved.image.array[:] = -1
        deconvolved.variance.array[:] = -1
        deconvolved.mask.array[:] = 0
        deconvolved.metadata["key"] = "changed"
        assert_cell_coadds_equal(coadd, original)
        self.assertEqual(coadd.metadata["key"], "value")

    def test_deconvolve_cell_coadd_without_provenance(self):
        """A ``CellCoadd`` with no patch or provenance can be deconvolved."""
        coadd = makeCellCoadd()
        coadd = CellCoadd(
            coadd.image, mask=coadd.mask, variance=coadd.variance, band="r", psf=coadd.psf
        )
        deconvolved = DeconvolveExposureTask().run(coadd, catalog=None, band="r").deconvolved
        self.assertIsInstance(deconvolved, CellCoadd)
        with self.assertRaises(AttributeError):
            deconvolved.provenance

    def test_run_quantum_cell_coadd(self):
        """With ``imageType="future"`` a ``CellCoadd`` is read from and
        written to the butler.
        """
        dataId = {"skymap": "skymap", "tract": 0, "patch": 0, "band": "r"}
        config = DeconvolveExposureTask.ConfigClass()
        config.useFootprints = False
        config.imageType = "future"
        task = DeconvolveExposureTask(config=config)
        connections = config.connections.ConnectionsClass(config=config)
        coadd = makeCellCoadd()

        with tempfile.TemporaryDirectory() as root:
            with Butler.from_config(Butler.makeRepo(root), writeable=True) as repo:
                butlerTests.addDataIdValue(repo, "instrument", "LSSTCam")
                butlerTests.addDataIdValue(repo, "physical_filter", "r_57", band="r")
                butlerTests.addDataIdValue(repo, "skymap", "skymap")
                butlerTests.addDataIdValue(repo, "tract", 0)
                butlerTests.addDataIdValue(repo, "patch", 0)
                for connection in (connections.coadd, connections.deconvolved):
                    butlerTests.addDatasetType(
                        repo, connection.name, set(dataId), connection.storageClass
                    )
                with butlerTests.makeTestCollection(repo, uniqueId=self.id()) as butler:
                    butler.put(coadd, connections.coadd.name, dataId)
                    quantum = makeQuantum(task, butler, dataId, {"coadd": dataId, "deconvolved": dataId})
                    runTestQuantum(task, butler, quantum, mockRun=False)
                    deconvolved = butler.get(connections.deconvolved.name, dataId)
        self._checkDeconvolvedCellCoadd(deconvolved, coadd)

    def test_deconvolve_with_nan_input(self):
        """A NaN pixel in the input does not propagate to the
        deconvolved output.

        The NaN is inserted at the center of the first source so it
        falls inside a detected footprint and is actually processed by
        the deconvolution (rather than being skipped as outside all
        footprints). Audit area C-11 lives here; if the contract
        changes, this test moves with it.
        """
        image = pipeline.build_image(SCENES["multi-blend"])
        detection = pipeline.detect(image)

        # Clone the multiband exposure so the NaN insertion does not
        # pollute the cached input shared with other tests.
        cloned = afwImage.MultibandExposure.fromExposures(
            image.bands,
            [image.mCoadd[band].clone() for band in image.bands],
        )
        yc, xc = SCENES["multi-blend"].models[0].center
        for band in image.bands:
            cloned[band].image.array[yc, xc] = np.nan

        # Run the deconvolve task directly; ``pipeline.deconvolve`` is
        # cached and would otherwise reuse the un-mutated input.
        task = DeconvolveExposureTask()
        for band in image.bands:
            result = task.run(cloned[band], detection.catalog)
            self.assertFalse(
                np.any(np.isnan(result.deconvolved.image.array)),
                f"NaN propagated to deconvolved output in {band} band",
            )


def setup_module(module):
    lsst.utils.tests.init()


class MemoryTester(lsst.utils.tests.MemoryTestCase):
    pass


if __name__ == "__main__":
    lsst.utils.tests.init()
    unittest.main()
