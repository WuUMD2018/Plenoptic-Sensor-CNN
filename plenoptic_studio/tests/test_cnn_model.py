"""Architecture, conditioning, safe checkpoint, and phase-metric regressions."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from plenoptic_studio.cnn.model import PlenopticCNN, load_checkpoint, complexity, HARDWARE_REFERENCE
from plenoptic_studio.cnn.train import evaluate, ArraySplit, read_manifest
from plenoptic_studio.optics import _pupil_grid, _azimuth, phase_residual


class CNNModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_hardware_and_image_paths_receive_gradients(self):
        torch.manual_seed(1)
        model = PlenopticCNN({"architecture": "tiny"}).eval()
        image = torch.rand(2, 2, 128, 128, requires_grad=True)
        hardware = torch.tensor([HARDWARE_REFERENCE] * 2, requires_grad=True)
        result = model(image, hardware)
        (result["coefficients"].sum() + result["charge_logits"].sum()).backward()
        self.assertEqual(result["coefficients"].shape, (2, 20))
        self.assertEqual(result["charge_logits"].shape, (2, 7))
        self.assertGreater(float(image.grad.abs().sum()), 0)
        self.assertTrue(bool((hardware.grad.abs().sum(0) > 0).all()))
        changed = hardware.detach().clone()
        changed[:, 1] *= 1.2
        self.assertGreater(float((model(image.detach(), changed)["coefficients"].detach() - result["coefficients"].detach()).abs().max()), 1e-6)

    def test_hardware_ablation_removes_all_calibration_paths(self):
        model = PlenopticCNN({"architecture": "tiny", "conditioning": False}).eval()
        image = torch.rand(1, 2, 128, 128)
        hardware = torch.tensor([HARDWARE_REFERENCE])
        a, b = model(image, hardware), model(image, hardware * 1.5)
        torch.testing.assert_close(a["coefficients"], b["coefficients"], rtol=0, atol=0)
        torch.testing.assert_close(a["charge_logits"], b["charge_logits"], rtol=0, atol=0)

    def test_checkpoint_roundtrip_and_invalid_schema(self):
        model = PlenopticCNN({"architecture": "tiny", "coeff_scales": [.2] * 20}).eval()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            torch.save({"schema_version": 1, "config": model.config, "state_dict": model.state_dict()}, path)
            restored, _ = load_checkpoint(path)
            image, hardware = torch.rand(1, 2, 128, 128), torch.tensor([HARDWARE_REFERENCE])
            for key, value in model(image, hardware).items():
                torch.testing.assert_close(value, restored(image, hardware)[key], rtol=0, atol=0)
            torch.save({"schema_version": 999}, path)
            with self.assertRaises(ValueError):
                load_checkpoint(path)

    def test_complexity_counts_executed_layers_and_two_flops_per_mac(self):
        conditioned = complexity(PlenopticCNN({"architecture": "tiny"}))
        ablated = complexity(PlenopticCNN({"architecture": "tiny", "conditioning": False}))
        self.assertEqual(conditioned["flops"], 2 * conditioned["macs"])
        self.assertGreater(conditioned["macs"], ablated["macs"])
        self.assertEqual(conditioned["macs"], sum(row["macs"] for row in conditioned["layers"]))
        self.assertIn("phase synthesis", conditioned["excluded"])

    def test_training_rejects_incomplete_manifest(self):
        import json
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "manifest.json").write_text(json.dumps({"schema_version": 1, "status": "generating"}))
            with self.assertRaisesRegex(ValueError, "complete"):
                read_manifest(folder)

    def test_evaluation_includes_wrong_topology_on_pixel_pupil(self):
        coefficient = np.zeros((2, 20), dtype=np.float32)
        predicted = coefficient.copy()
        predicted[1, 3] = .2
        class Fixed(torch.nn.Module):
            def forward(self, images, hardware):
                return {"coefficients": torch.tensor(predicted),
                        "charge_logits": torch.tensor([[10., 0., 0., 0., 0., 0., 0.],
                                                        [0., 0., 10., 0., 0., 0., 0.]])}
        with tempfile.TemporaryDirectory() as folder:
            arrays = {"images": np.zeros((2, 2, 128, 128), np.float16),
                      "hardware": np.array([HARDWARE_REFERENCE] * 2, np.float32),
                      "coefficients": coefficient, "charges": np.array([0, 1]),
                      "hardware_id": np.array([0, 0]), "sample_id": np.array([10, 11])}
            for key, value in arrays.items():
                np.save(Path(folder) / f"{key}.npy", value)
            report = evaluate(Fixed(), ArraySplit(folder), include_rows=True)
            preloaded = evaluate(Fixed(), ArraySplit(folder, preload=True), include_rows=True)
            self.assertEqual(report, preloaded)
            self.assertEqual(report["charge_accuracy"], .5)
            axis, mask, _, basis = _pupil_grid(8., 10., 80)
            theta, _ = _azimuth(axis)
            truth = theta
            estimate = 2 * theta + .2 * basis[4]
            error = phase_residual(truth, estimate, mask, wrapped=True)
            expected = np.sqrt(np.mean(error[mask] ** 2))
            self.assertAlmostEqual(report["rows"][1]["circular_rmse_rad"], expected, places=5)
            self.assertGreater(report["rows"][1]["circular_rmse_rad"], 1.)


if __name__ == "__main__":
    unittest.main()
