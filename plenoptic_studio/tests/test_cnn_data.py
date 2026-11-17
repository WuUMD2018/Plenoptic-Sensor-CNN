"""Physical parity, leakage controls and reproducibility of CNN dataset inputs."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace

import numpy as np

try:
    import torch
    from plenoptic_studio.cnn.forward import (HARDWARE_FIELDS, TorchOpticalModel,
                                              parameters_to_hardware, preprocess_images)
    from plenoptic_studio.cnn.data import generate_dataset, load_split, make_hardware_designs, TRAIN_BOUNDS
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from plenoptic_studio.optics import OpticalModel, Parameters


@unittest.skipUnless(TORCH_AVAILABLE, "CNN tests require optional PyTorch")
class TorchPhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model = OpticalModel(Parameters(pixel_um=10, bandwidth_nm=20), pupil_resolution=33, camera_min=96)
        cls.coefficients = np.random.default_rng(312).normal(0, .08, (4, 20))
        cls.charges = np.array([0, 1, 4, 6])
        cls.expected = np.stack([cls.model.forward(c, vortex_charge=int(q))
                                 for c, q in zip(cls.coefficients, cls.charges)])

    def test_double_and_float32_match_cpu_reference(self):
        for precision, tolerance in (("float64", 2e-12), ("float32", 2e-5)):
            with self.subTest(precision=precision):
                result = TorchOpticalModel(self.model, precision=precision).forward(self.coefficients, self.charges).numpy()
                relative = np.linalg.norm(result-self.expected)/np.linalg.norm(self.expected)
                self.assertLess(relative, tolerance)
                np.testing.assert_allclose(result.sum(axis=(1, 2)), 1, atol=2e-7)
                self.assertTrue((result >= 0).all())

    def test_cuda_matches_cpu_reference_when_available(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        for precision, tolerance in (("float64", 2e-12), ("float32", 3e-5)):
            result = TorchOpticalModel(self.model, device="cuda", precision=precision)(self.coefficients, self.charges).cpu().numpy()
            self.assertLess(np.linalg.norm(result-self.expected)/np.linalg.norm(self.expected), tolerance)

    def test_preprocessing_is_intensity_scale_invariant_and_has_documented_channels(self):
        raw = torch.from_numpy(self.expected)
        a = preprocess_images(raw, size=64)
        b = preprocess_images(17*raw, size=64)
        self.assertEqual(tuple(a.shape), (4, 2, 64, 64))
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(a[:, 0].square().mean((-2, -1)), torch.ones(4, dtype=a.dtype))
        torch.testing.assert_close(a[:, 1], torch.log1p(a[:, 0].square()))
        with self.assertRaises(ValueError):
            preprocess_images(torch.zeros(2, 8, 8))

    def test_hardware_input_excludes_charge_and_phase_amplitude(self):
        p = Parameters()
        self.assertEqual(len(HARDWARE_FIELDS), 8)
        self.assertNotIn("vortex_charge", HARDWARE_FIELDS)
        self.assertNotIn("phase_ptp_rad", HARDWARE_FIELDS)
        np.testing.assert_array_equal(parameters_to_hardware(p),
                                      parameters_to_hardware(replace(p, vortex_charge=6, phase_ptp_rad=8)))


@unittest.skipUnless(TORCH_AVAILABLE, "CNN tests require optional PyTorch")
class DatasetContractTests(unittest.TestCase):
    def test_hardware_holdouts_are_disjoint_and_obey_domain_labels(self):
        designs = make_hardware_designs(125)
        self.assertEqual(len(designs), 48)
        seen = [row for row in designs if row["group"] == "seen"]
        self.assertEqual(len(seen), 32)
        exact = {key: float(getattr(Parameters(), key)) for key in HARDWARE_FIELDS}
        self.assertEqual(seen[0]["parameters"], exact)
        serial = [json.dumps(row["parameters"], sort_keys=True) for row in designs]
        self.assertEqual(len(serial), len(set(serial)))
        for row in designs:
            p = row["parameters"]
            self.assertGreater(p["objective_focal_mm"]/p["objective_diameter_mm"], p["mla_focal_mm"]/(p["mla_pitch_um"]*.001))
            self.assertLessEqual(p["beam_diameter_mm"], p["objective_diameter_mm"])
            inside = all(low <= p[key] <= high for key, (low, high) in TRAIN_BOUNDS.items())
            self.assertEqual(inside, row["group"] != "ood_extrapolation")

    def test_memmap_dataset_has_disjoint_ids_physical_labels_and_verified_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            manifest = generate_dataset(root, train=14, val=7, test=7, ood=8, seed=125,
                                        device="cpu", batch_size=3, seen_designs=3, heldout_designs=1,
                                        pupil_resolution=32, camera_min=96, progress=None)
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(len(manifest["dataset_sha256"]), 64)
            ids = set()
            for split in manifest["splits"]:
                data = load_split(root, split)
                count = manifest["splits"][split]["count"]
                self.assertEqual(data["images"].shape, (count, 2, 128, 128))
                self.assertEqual(data["images"].dtype, np.float16)
                self.assertEqual(data["hardware"].shape, (count, 8))
                self.assertEqual(data["coefficients"].shape, (count, 20))
                self.assertFalse(ids.intersection(data["sample_id"].tolist()))
                ids.update(data["sample_id"].tolist())
                self.assertTrue(np.isfinite(data["images"]).all())
                if split in ("val", "test"):
                    self.assertTrue((data["smooth_ptp"] > 0).all())
                    self.assertTrue((data["mixture_kind"] != 0).all())
                allowed = {row["hardware_id"] for row in manifest["designs"]
                           if row["group"] == ("seen" if split in ("train", "val", "test") else split)}
                self.assertTrue(set(data["hardware_id"].tolist()) <= allowed)
                for descriptor in manifest["splits"][split]["files"].values():
                    self.assertEqual(hashlib.sha256((root / descriptor["file"]).read_bytes()).hexdigest(), descriptor["sha256"])
                for array in data.values():
                    array._mmap.close()
            # Rebuild a raw observation from saved physical labels and full
            # precision calibration; no target amplitude or charge enters input.
            data = load_split(root, "test")
            design_id = int(data["hardware_id"][0])
            design = next(row for row in manifest["designs"] if row["hardware_id"] == design_id)
            model = OpticalModel(Parameters(**design["parameters"]), pupil_resolution=32, camera_min=96)
            raw = model.forward(data["coefficients"][0], vortex_charge=int(data["charges"][0]))
            reconstructed_input = preprocess_images(torch.from_numpy(raw))[0].numpy()
            np.testing.assert_allclose(data["images"][0], reconstructed_input, atol=.004, rtol=.001)
            with self.assertRaises(FileExistsError):
                generate_dataset(root, train=1, val=1, test=1, ood=2, progress=None)
            for array in data.values():
                array._mmap.close()

    def test_label_generation_is_reproducible_across_batch_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp) / "first", Path(tmp) / "second"]
            for root, batch_size in zip(roots, (2, 7)):
                generate_dataset(root, train=7, val=1, test=1, ood=2, seed=99,
                                 batch_size=batch_size, seen_designs=2, heldout_designs=1,
                                 pupil_resolution=24, camera_min=96, progress=None)
            for split in ("train", "val", "test", "ood_interpolation", "ood_extrapolation"):
                first, second = [load_split(root, split, mmap_mode=None) for root in roots]
                for name in ("hardware", "coefficients", "charges", "hardware_id", "sample_id", "smooth_ptp", "mixture_kind"):
                    np.testing.assert_array_equal(first[name], second[name])
                np.testing.assert_allclose(first["images"], second["images"], atol=.002, rtol=.001)


if __name__ == "__main__":
    unittest.main()
