"""Benchmark contracts that prevent misleading comparisons or charge leakage."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from plenoptic_studio.cnn.benchmark import (ForwardCostCounter, common_support,
                                          geometric_cost, phase_metrics,
                                          select_cases, summarize)


class BenchmarkTests(unittest.TestCase):
    def test_circular_metric_removes_only_global_phase(self):
        theta = np.linspace(-np.pi, np.pi, 120, endpoint=False).reshape(10, 12)
        mask = np.ones(theta.shape, dtype=bool)
        result = phase_metrics(4 * theta, 4 * theta + 2.1 + 6 * np.pi, mask)
        self.assertLess(result["circular_rmse_rad"], 1e-12)
        self.assertGreater(phase_metrics(4 * theta, 3 * theta + 2.1, mask)["circular_rmse_rad"], 1)
        self.assertIsNone(phase_metrics(theta, theta, ~mask)["circular_rmse_rad"])

    def test_common_support_applies_identical_missing_pixels(self):
        pupil = np.ones((5, 5), dtype=bool)
        declared = pupil.copy()
        declared[2, 2] = False
        phase = np.zeros((5, 5))
        phase[0, 0] = np.nan
        sensor_mask = pupil.copy()
        sensor_mask[:, -1] = False
        outputs = [{"phase": np.zeros((5, 5)), "mask": pupil},
                   {"phase": phase, "mask": sensor_mask}]
        common = common_support(pupil, declared, outputs)
        self.assertEqual(int(common.sum()), 18)
        self.assertFalse(common_support(pupil, declared, outputs + [{}]).any())
        with self.assertRaises(ValueError):
            common_support(pupil, declared, [{"phase": np.zeros((4, 4)), "mask": pupil}])

    def test_missing_and_out_of_range_charge_are_not_clipped(self):
        cases = []
        for index, charge in enumerate((0, 7, None)):
            cases.append({"split": "test", "input_charge": 0, "common_pupil_coverage_pct": 80,
                          "methods": {"paper": {"recovered_charge": charge,
                                                "continuous_charge": 7.2 if index == 1 else None,
                                                "latencies_ms": [10 + index]}}})
        row = next(r for r in summarize(cases) if r["split"] == "all")
        self.assertEqual(row["charge_available_cases"], 2)
        self.assertAlmostEqual(row["charge_accuracy_pct_all_cases"], 100 / 3)
        self.assertEqual(row["continuous_charge_mae"], 7.2)
        self.assertEqual(row["common_metric_cases"], 0)

    def test_partial_geometric_cost_counts_both_solves(self):
        diagnostics = {"global_lmse": {"edge_count": 10, "connected_components": 1, "lsqr_iterations": 5},
                       "branchcut_lmse": {"edge_count": 8, "connected_components": 1, "lsqr_iterations": 6}}
        result = geometric_cost(diagnostics)
        self.assertEqual(result["estimated_dominant_spmv_flops"], 4 * (21 * 5 + 17 * 6))
        self.assertIsNone(result["total_flops"])
        self.assertIn("mapping", result["excluded"])

    def test_counter_derivative_and_spectral_fields_and_restoration(self):
        class FakeModel:
            n, pupil_resolution, wavelengths = 8, 5, [1, 2, 3]
            def forward(self, coefficients, derivatives=False, cancel=None, *, vortex_charge=None):
                return vortex_charge
        model = FakeModel()
        with ForwardCostCounter(model) as counter:
            self.assertEqual(model.forward([], vortex_charge=4), 4)
            model.forward([], derivatives=True, vortex_charge=2)
        self.assertNotIn("forward", model.__dict__)
        result = counter.result()
        self.assertEqual(result["propagated_fields_including_spectral_nodes"], 66)
        self.assertEqual(result["derivative_forward_calls"], 1)
        self.assertEqual(result["estimated_complex_matmul_real_flops"], 66 * 8 * 13 * 38)
        self.assertIsNone(result["total_flops"])
        with self.assertRaises(RuntimeError):
            with ForwardCostCounter(model):
                raise RuntimeError("test restoration on failure")
        self.assertNotIn("forward", model.__dict__)

    def test_selection_uses_stored_ids_and_exact_manifest_geometry(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            full_value = 400.123456789
            (root / "manifest.json").write_text(json.dumps({"designs": [
                {"hardware_id": 123, "parameters": {"objective_focal_mm": full_value}}]}))
            split = root / "test"
            split.mkdir()
            np.save(split / "coefficients.npy", np.zeros((14, 20), np.float32))
            np.save(split / "charges.npy", np.tile(np.arange(7), 2))
            np.save(split / "hardware_id.npy", np.full(14, 123))
            np.save(split / "sample_id.npy", np.r_[np.arange(20, 27), np.arange(10, 17)])
            _, cases = select_cases(root, ["test"])
            self.assertEqual([c["sample_id"] for c in cases], list(range(10, 17)))
            self.assertEqual(cases[0]["parameters"]["objective_focal_mm"], full_value)
            with self.assertRaises(ValueError):
                select_cases(root, ["test"], per_charge=3)

    def test_small_end_to_end_report_with_actual_inference(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is optional for pure benchmark-contract tests.")
        from plenoptic_studio.cnn.benchmark import run_benchmark
        from plenoptic_studio.cnn.forward import HARDWARE_FIELDS
        from plenoptic_studio.cnn.model import PlenopticCNN
        from plenoptic_studio.optics import Parameters
        from dataclasses import asdict
        parameters = asdict(Parameters(pixel_um=20, bandwidth_nm=0))
        parameters = {key: parameters[key] for key in HARDWARE_FIELDS}
        cases = [{"case_id": "test:0", "split": "test", "row_index": 0,
                  "sample_id": 0, "hardware_id": 0, "input_charge": 0,
                  "coefficients_rad": [0.] * 20, "parameters": parameters}]
        manifest = {"sampling": {"pupil_resolution": 16, "camera_min": 32}}
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                model = PlenopticCNN({"architecture": "tiny"})
                checkpoint = root / "untrained_test_only.pt"
                torch.save({"schema_version": 1, "config": model.config,
                            "state_dict": model.state_dict(),
                            "training": {"hardware_fields": list(HARDWARE_FIELDS),
                                         "hardware_bounds": [[0., 10000.]] * 8}}, checkpoint)
                with patch("plenoptic_studio.cnn.benchmark.select_cases", return_value=(manifest, cases)):
                    report = run_benchmark(root, checkpoint, root / "report", cnn_repeats=1,
                                           max_nfev=1, save_arrays=True)
                self.assertTrue(report["completed"])
                result = report["cases"][0]
                self.assertEqual(len(result["methods"]), 4)
                self.assertGreater(result["common_pupil_coverage_pct"], 0)
                self.assertFalse(any(r.get("error") for r in result["methods"].values()))
                coherent = result["methods"]["coherent_nonlinear_cpu"]
                self.assertEqual(coherent["recovered_charge"], 0)
                self.assertGreater(coherent["cost"]["forward_calls"], 0)
                self.assertTrue((root / "report" / "benchmark.csv").is_file())
                self.assertTrue((root / "report" / "test_0.npz").is_file())
                reloaded = json.loads((root / "report" / "benchmark.json").read_text())
                self.assertEqual(reloaded["expected_cases"], 1)
        finally:
            torch.set_num_threads(old_threads)


if __name__ == "__main__":
    unittest.main()
