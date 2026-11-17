"""Robustness protocol checks that do not require a trained model or a GPU."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from plenoptic_studio.optics import OpticalModel, Parameters
from plenoptic_studio.cnn.robustness import (generate_camera_pair, modal_metrics,
                                           phase_on_grid, poisson_observation, _select_test_cases)


class RobustnessProtocolTests(unittest.TestCase):
    def test_refinement_preserves_coefficients_without_ptp_normalization(self):
        parameters = Parameters(pixel_um=10, bandwidth_nm=0, phase_ptp_rad=37, vortex_charge=6)
        coefficients = np.zeros(20)
        coefficients[[2, 6, 10]] = [1.2, -.3, .12]
        original = coefficients.copy()
        calls = []
        forward = OpticalModel.forward
        def observe(model, supplied, *args, **kwargs):
            calls.append((model.pupil_resolution, np.asarray(supplied).copy(), kwargs["vortex_charge"]))
            return forward(model, supplied, *args, **kwargs)
        with patch.object(OpticalModel, "forward", new=observe):
            low, high = generate_camera_pair(parameters, coefficients, 4,
                                             base_resolution=24, refined_resolution=36, camera_min=96)
        np.testing.assert_array_equal(coefficients, original)
        self.assertEqual([row[0] for row in calls], [24, 36])
        self.assertEqual([row[2] for row in calls], [4, 4])
        for _, passed, _ in calls:
            np.testing.assert_array_equal(passed, original)
        direct = OpticalModel(replace(parameters, phase_ptp_rad=0, vortex_charge=0),
                              pupil_resolution=36, camera_min=96).forward(original, vortex_charge=4)
        np.testing.assert_allclose(high, direct, atol=0, rtol=0)
        self.assertEqual(low.shape, high.shape)
        self.assertAlmostEqual(low.sum(), 1)
        self.assertAlmostEqual(high.sum(), 1)

    def test_phase_synthesis_ignores_generating_ptp_and_parameter_charge(self):
        coefficients = np.linspace(-.15, .15, 20)
        phase, mask = phase_on_grid(Parameters(), coefficients, 4)
        changed, changed_mask = phase_on_grid(Parameters(phase_ptp_rad=100, vortex_charge=6), coefficients, 4)
        np.testing.assert_array_equal(phase, changed)
        np.testing.assert_array_equal(mask, changed_mask)

    def test_identical_modal_prediction_has_zero_error(self):
        coefficients = np.random.default_rng(84).normal(0, .2, 20)
        for charge in range(7):
            result = modal_metrics(Parameters(), coefficients, charge, coefficients, charge)
            self.assertTrue(result["charge_correct"])
            self.assertEqual(result["coefficient_rmse_rad"], 0)
            self.assertEqual(result["circular_rmse_rad"], 0)
            self.assertEqual(result["circular_score_percent"], 100)
        wrong_charge = modal_metrics(Parameters(), coefficients, 4, coefficients, 3)
        self.assertFalse(wrong_charge["charge_correct"])
        self.assertGreater(wrong_charge["circular_rmse_rad"], 1)

    def test_poisson_counts_are_reproducible_and_use_only_camera_probabilities(self):
        image = np.arange(1, 101, dtype=float).reshape(10, 10)
        first, total = poisson_observation(image, 100000, [19, 20, 21])
        repeated, repeated_total = poisson_observation(image, 100000, [19, 20, 21])
        scaled, scaled_total = poisson_observation(image*2, 100000, [19, 20, 21])
        different, _ = poisson_observation(image, 100000, [19, 20, 22])
        np.testing.assert_array_equal(first, repeated)
        np.testing.assert_array_equal(first, scaled)
        self.assertEqual(total, repeated_total)
        self.assertEqual(total, scaled_total)
        self.assertFalse(np.array_equal(first, different))
        self.assertAlmostEqual(first.sum(), 1)
        self.assertTrue((first >= 0).all())
        np.testing.assert_allclose(first*total, np.round(first*total), atol=1e-12)

    def test_invalid_poisson_inputs_fail_instead_of_using_clean_truth(self):
        for image, photons in ((np.zeros((2, 2)), 1e5), (-np.ones((2, 2)), 1e5),
                               (np.ones((2, 2)), 0), (np.ones((2, 2)), np.inf)):
            with self.assertRaises(ValueError):
                poisson_observation(image, photons, 1)
        with self.assertRaises(ValueError):
            poisson_observation(np.ones((2, 2)), 1e-12, 1)

    def test_training_id_overlap_is_rejected_before_inference(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "train").mkdir()
            np.save(root / "train" / "sample_id.npy", np.array([11, 12, 13], dtype=np.int64))
            manifest = {"status": "complete", "sampling": {"pupil_resolution": 80}}
            with patch("plenoptic_studio.cnn.benchmark.select_cases",
                       return_value=(manifest, [{"sample_id": 12}])):
                with self.assertRaises(ValueError):
                    _select_test_cases(root, 1)
            with patch("plenoptic_studio.cnn.benchmark.select_cases",
                       return_value=(manifest, [{"sample_id": 24}])):
                _, cases = _select_test_cases(root, 1)
                self.assertEqual(cases[0]["sample_id"], 24)


if __name__ == "__main__":
    unittest.main()
