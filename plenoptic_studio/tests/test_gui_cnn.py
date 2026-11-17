"""CNN routing, safe loading, truth isolation and completed-result snapshots."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import torch
    from PySide6 import QtTest, QtWidgets
    from plenoptic_studio import gui
    from plenoptic_studio.cnn.forward import HARDWARE_FIELDS, parameters_to_hardware, preprocess_images
    from plenoptic_studio.cnn.inference import load_model, simulate_cnn
    from plenoptic_studio.cnn.model import PlenopticCNN
    from plenoptic_studio.optics import Parameters
    CNN_GUI_AVAILABLE = True
except ImportError:
    CNN_GUI_AVAILABLE = False


@unittest.skipUnless(CNN_GUI_AVAILABLE, "Torch and GUI dependencies are required")
class CnnGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        gui.configure_app(cls.app)
        cls.folder = tempfile.TemporaryDirectory()
        cls.checkpoint = Path(cls.folder.name) / "tiny_fixture.pt"
        torch.manual_seed(17)
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        model = PlenopticCNN({"architecture": "tiny"})
        physical = parameters_to_hardware(Parameters())
        # One real training update produces a safe, tiny test artifact. Tests
        # exercise its data path, never claim it is an accurate trained model.
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        output = model(preprocess_images(torch.ones(1, 32, 32)), torch.tensor(physical[None]))
        loss = output["coefficients"].square().mean() + torch.nn.functional.cross_entropy(output["charge_logits"], torch.tensor([2]))
        loss.backward()
        optimizer.step()
        torch.save({"schema_version": 1, "config": model.config,
                    "state_dict": model.state_dict(), "training": {
                        "hardware_fields": list(HARDWARE_FIELDS),
                        "hardware_bounds": [[float(v)*.9, float(v)*1.1] for v in physical],
                        "hardware_designs": [physical.tolist()],
                        "manifest_hash": "unit-test-trained-tiny"}, "metrics": {}}, cls.checkpoint)
        cls.predictor = load_model(cls.checkpoint)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)
        cls.folder.cleanup()

    def wait_finished(self, window):
        deadline = time.monotonic() + 20
        while window.busy and time.monotonic() < deadline:
            self.app.processEvents()
            QtTest.QTest.qWait(5)
        self.assertFalse(window.busy, "CNN worker did not finish")

    def test_default_requires_checkpoint_and_reference_is_explicit(self):
        window = gui.MainWindow(checkpoint_path=Path(self.folder.name) / "missing.pt")
        self.assertEqual(window.reconstruction_backend.currentData(), "cnn")
        self.assertIn("CNN", window.windowTitle())
        self.assertFalse(window.run_button.isEnabled())
        window.validate_mode.setChecked(True)
        self.assertFalse(window.validate_button.isEnabled())
        with patch.object(gui, "simulate") as reference:
            window._run()
            reference.assert_not_called()
        self.assertFalse(window.busy)
        self.assertIn("checkpoint", window.last_error)
        window.reconstruction_backend.setCurrentIndex(window.reconstruction_backend.findData("coherent"))
        self.assertTrue(window.run_button.isEnabled())
        self.assertTrue(window.validate_button.isEnabled())
        window.close()

    def test_safe_checkpoint_load_and_physical_domain_status(self):
        window = gui.MainWindow(checkpoint_path=self.checkpoint)
        self.assertTrue(window.run_button.isEnabled())
        self.assertEqual(window.cnn_predictor.payload["training"]["manifest_hash"], "unit-test-trained-tiny")
        window.vortex_control.slider.setValue(6)
        window.controls["phase_ptp_rad"].box.setValue(400)
        self.assertIn("within training bounds", window.checkpoint_status.text())
        window.controls["wavelength_nm"].box.setValue(900)
        self.assertIn("training-domain warning", window.checkpoint_status.text())
        self.assertIn("wavelength_nm", window.checkpoint_status.toolTip())
        invalid = Path(self.folder.name) / "invalid.pt"
        torch.save({"schema_version": 999}, invalid)
        self.assertFalse(window.load_checkpoint(invalid))
        self.assertFalse(window.run_button.isEnabled())
        self.assertIn("schema", window.checkpoint_error)
        window.close()

    def test_prediction_uses_image_and_physical_eight_only(self):
        image = np.arange(32*32, dtype=float).reshape(32, 32) + 1
        original = Parameters()
        # Even invalid generation-only fields must not be inspected by inference.
        unrelated_truth = replace(original, phase_ptp_rad=-999., vortex_charge=999)
        first = self.predictor.predict_image(image, original)
        second = self.predictor.predict_image(image, unrelated_truth)
        np.testing.assert_array_equal(first.phase, second.phase)
        np.testing.assert_array_equal(first.coefficients, second.coefficients)
        self.assertEqual(first.vortex_charge, second.vortex_charge)
        self.assertEqual(len(first.metadata["cnn_hardware_inputs"]), 8)
        self.assertNotIn("phase_ptp_rad", first.metadata["cnn_hardware_fields"])
        self.assertNotIn("vortex_charge", first.metadata["cnn_hardware_fields"])
        self.assertGreater(first.metadata["inference_latency_ms"], 0)
        self.assertIn("excludes optical", first.metadata["inference_latency_scope"])

    def test_unseen_hardware_combination_warns_inside_individual_bounds(self):
        original = Parameters()
        unseen = replace(original, objective_focal_mm=original.objective_focal_mm*1.01)
        self.assertTrue(self.predictor.hardware_seen_in_training(original))
        self.assertFalse(self.predictor.hardware_seen_in_training(unseen))
        warnings = self.predictor.domain_warnings(unseen)
        self.assertEqual(warnings, ["Hardware combination was not included in training; in-range values do not guarantee accuracy."])
        prediction = self.predictor.predict_image(np.ones((16, 16)), unseen)
        self.assertFalse(prediction.metadata["cnn_hardware_seen_in_training"])
        self.assertEqual(prediction.metadata["cnn_domain_warnings"], warnings)
        window = gui.MainWindow(checkpoint_path=self.checkpoint)
        window.controls["objective_focal_mm"].box.setValue(unseen.objective_focal_mm)
        self.assertIn("training-domain warning", window.checkpoint_status.text())
        self.assertIn("Hardware combination", window.checkpoint_status.toolTip())
        self.assertTrue(window.run_button.isEnabled())
        window.close()

    def test_cnn_worker_locks_model_and_saves_original_snapshot(self):
        window = gui.MainWindow(checkpoint_path=self.checkpoint)
        window.vortex_control.slider.setValue(2)
        params = window.parameters()
        with patch.object(gui, "simulate", side_effect=AssertionError("CNN must never fall back")):
            window._run()
            self.assertFalse(window.reconstruction_backend.isEnabled())
            self.assertFalse(window.load_checkpoint_button.isEnabled())
            self.assertIs(window.worker.predictor, window.cnn_predictor)
            self.wait_finished(window)
        self.assertIsNone(window.last_error)
        result = window.current_result
        self.assertEqual(result.metadata["reconstruction_method"], "cnn")
        self.assertEqual(result.metadata["parameters"]["vortex_charge"], 2)
        self.assertEqual(result.metadata["parameters"]["wavelength_nm"], params.wavelength_nm)
        self.assertIn("ms network", window.plot_label.text())
        window.controls["wavelength_nm"].box.setValue(780)
        window.reconstruction_backend.setCurrentIndex(1)
        target = Path(self.folder.name) / "snapshot.npz"
        window._save_result(target, result)
        with np.load(target, allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata_json"]))
            self.assertEqual(metadata["reconstruction_method"], "cnn")
            self.assertEqual(metadata["parameters"]["wavelength_nm"], params.wavelength_nm)
            self.assertEqual(metadata["cnn_checkpoint_sha256"], self.predictor.checkpoint_sha256)
        window.close()

    def test_both_validation_routes_use_cnn_and_preserve_callback_indices(self):
        result = simulate_cnn(Parameters(vortex_charge=1, phase_ptp_rad=0), np.zeros(21), self.predictor)
        for kind, function in (("zernike", "validate_all_cnn"), ("vortex", "validate_vortex_charges_cnn")):
            received = []
            def validator(params, predictor, progress=None, cancel=None, result_callback=None):
                self.assertIs(predictor, self.predictor)
                result_callback(0, result)
                return [result]
            worker = gui.SimulationWorker(Parameters(), np.zeros(21), True, kind, backend="cnn", predictor=self.predictor)
            worker.result.connect(lambda index, item: received.append((index, item)))
            with patch.object(gui, function, side_effect=validator) as called, patch.object(gui, "validate_all") as legacy_noll, patch.object(gui, "validate_vortex_charges") as legacy_vortex:
                worker.run()
                called.assert_called_once()
                legacy_noll.assert_not_called()
                legacy_vortex.assert_not_called()
            self.assertEqual(received, [(1, result)])


if __name__ == "__main__":
    unittest.main()
