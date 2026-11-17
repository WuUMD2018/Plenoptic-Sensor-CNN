"""Generate reproducible, disjoint synthetic datasets for CNN wavefront inference.

Run ``python -m plenoptic_studio.cnn.data --output DATASET --device cuda``.
Each split consists of NumPy memmaps, allowing training without loading the full
dataset into RAM. All labels are physical coefficients, never relative weights.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from ..optics import OpticalModel, Parameters
from .forward import HARDWARE_FIELDS, TorchOpticalModel, parameters_to_hardware, preprocess_images


SPLITS = ("train", "val", "test", "ood_interpolation", "ood_extrapolation")
ARRAY_NAMES = ("images", "hardware", "coefficients", "charges", "hardware_id",
               "sample_id", "smooth_ptp", "mixture_kind")
MIXTURE_NAMES = {0: "pure_vortex_or_flat", 1: "single_zernike", 2: "sparse_signed", 3: "dense_signed"}
TRAIN_BOUNDS = {
    "objective_diameter_mm": (8., 12.), "objective_focal_mm": (320., 480.),
    "mla_pitch_um": (125., 175.), "mla_focal_mm": (4., 6.),
    "beam_diameter_mm": (6., 9.), "pixel_um": (4., 6.),
    "wavelength_nm": (532., 780.), "bandwidth_nm": (0., 1.),
}
PROFILES = {
    "reference": dict(train=28000, val=3500, test=3500, ood=1400),
    "pilot": dict(train=2100, val=700, test=700, ood=280),
    "full": dict(train=100000, val=10000, test=10000, ood=4000),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_manifest(output, manifest):
    temporary = output / "manifest.tmp.json"
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary.replace(output / "manifest.json")


def _safe_design(values):
    return (values["beam_diameter_mm"] <= values["objective_diameter_mm"] and
            values["objective_focal_mm"]/values["objective_diameter_mm"] >
            values["mla_focal_mm"]/(values["mla_pitch_um"]*1e-3))


def make_hardware_designs(seed: int, seen_count=32, heldout_count=8):
    """Finite known/held-out calibration tables, including the exact default."""
    if not 2 <= seen_count < 100 or not 1 <= heldout_count <= 100:
        raise ValueError("Use 2..99 seen designs and 1..100 designs per OOD group.")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 741]))
    default = {field: float(getattr(Parameters(), field)) for field in HARDWARE_FIELDS}
    designs = [{"hardware_id": 0, "group": "seen", "parameters": default}]
    def sample(extrapolation_index=None):
        for _ in range(10000):
            values = {key: float(rng.uniform(*bounds)) for key, bounds in TRAIN_BOUNDS.items()}
            if extrapolation_index is not None:
                feature = HARDWARE_FIELDS[extrapolation_index % len(HARDWARE_FIELDS)]
                outer = {
                    "objective_diameter_mm": (12.5, 14.), "objective_focal_mm": (520., 650.),
                    "mla_pitch_um": (185., 210.), "mla_focal_mm": (6.3, 7.),
                    "beam_diameter_mm": (9.2, 10.5), "pixel_um": (6.3, 7.5),
                    "wavelength_nm": (450., 510.), "bandwidth_nm": (2., 8.),
                }
                values[feature] = float(rng.uniform(*outer[feature]))
                # Long microlens focal lengths need a correspondingly slower
                # objective; keep the overlap condition instead of clipping it.
                if feature == "mla_focal_mm":
                    values["objective_focal_mm"] = float(rng.uniform(520., 650.))
            if _safe_design(values):
                return values
        raise RuntimeError("Could not draw a valid hardware configuration.")
    for index in range(1, seen_count):
        designs.append({"hardware_id": index, "group": "seen", "parameters": sample()})
    for group, offset in (("ood_interpolation", 100), ("ood_extrapolation", 200)):
        for index in range(heldout_count):
            designs.append({"hardware_id": offset+index, "group": group,
                            "parameters": sample(index if group == "ood_extrapolation" else None)})
    return designs


def _hardware_assignments(rng, count, designs, split):
    group = "seen" if split in ("train", "val", "test") else split
    ids = [row["hardware_id"] for row in designs if row["group"] == group]
    if group == "seen":
        default_count = int(round(count*.25))
        others = np.resize(rng.permutation(ids[1:]), count-default_count)
        assignments = np.r_[np.zeros(default_count, dtype=np.int32), others].astype(np.int32)
    else:
        assignments = np.resize(rng.permutation(ids), count).astype(np.int32)
    rng.shuffle(assignments)
    return assignments


def _sample_coefficients(rng, count, model, allow_flat):
    """Draw signed shapes and normalize only their smooth Zernike phase PTP."""
    probabilities = (.10, .15, .50, .25) if allow_flat else (0., .20, .55, .25)
    kind = rng.choice(4, size=count, p=probabilities).astype(np.uint8)
    weights = np.zeros((count, 20), dtype=np.float64)
    for index, category in enumerate(kind):
        if category == 0:
            continue
        active = 1 if category == 1 else (int(rng.integers(2, 7)) if category == 2 else 20)
        modes = rng.choice(20, size=active, replace=False)
        weights[index, modes] = rng.normal(size=active)
    requested_ptp = rng.uniform(.05, 8., count)
    requested_ptp[kind == 0] = 0
    basis = model.basis[1:, model.mask]
    span = np.empty(count)
    # Bound temporary pupil maps even when one design has tens of thousands of
    # samples. This chunk size does not change RNG consumption or label draws.
    for start in range(0, count, 512):
        span[start:start+512] = np.ptp(weights[start:start+512] @ basis, axis=1)
    scale = np.divide(requested_ptp, span, out=np.zeros(count), where=span > 1e-15)
    return (weights*scale[:, None]).astype(np.float32), requested_ptp.astype(np.float32), kind


def load_split(root, split, mmap_mode="r"):
    """Load a split's arrays; image channels contain no label-side information."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    directory = Path(root) / split
    return {name: np.load(directory / f"{name}.npy", mmap_mode=mmap_mode, allow_pickle=False)
            for name in ARRAY_NAMES}


def generate_dataset(output, *, train=28000, val=3500, test=3500, ood=1400,
                     seed=20261118, device="cpu", batch_size=128, precision="float32",
                     profile="reference", seen_designs=32, heldout_designs=8,
                     pupil_resolution=80, camera_min=192, image_size=128, progress=print):
    """Write reproducible memmaps and a content-hashed manifest to an empty folder."""
    output = Path(output)
    counts = {"train": train, "val": val, "test": test,
              "ood_interpolation": (ood+1)//2, "ood_extrapolation": ood//2}
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be a nonnegative 32-bit integer.")
    if any(int(count) != count or not 0 <= count < 100000000 for count in counts.values()):
        raise ValueError("Split counts must be integers from zero through 99,999,999.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Dataset output must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    designs = make_hardware_designs(seed, seen_designs, heldout_designs)
    design_table = {row["hardware_id"]: row for row in designs}
    manifest = {
        "schema_version": 1, "status": "generating", "seed": seed, "profile": profile,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hardware_fields": list(HARDWARE_FIELDS), "coefficient_noll_indices": list(range(2, 22)),
        "charge_classes": list(range(7)), "designs": designs,
        "sampling": {"pupil_resolution": pupil_resolution, "camera_min": camera_min, "image_size": image_size},
        "generation_precision": precision, "generation_device": str(device),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
        "preprocessing": {"resize": "area", "normalization": "divide resized intensity by its per-image mean",
                          "channels": ["sqrt(mean_normalized_intensity)", "log1p(mean_normalized_intensity)"],
                          "storage_dtype": "float16", "hardware_input": "eight raw physical parameters only",
                          "excluded_inputs": ["charge", "phase_ptp_rad", "Zernike coefficients"]},
        "labels": {"coefficient_units": "radians at central wavelength", "positive_smooth_ptp_rad": [.05, 8.],
                   "mixture_names": MIXTURE_NAMES,
                   "mixture_probabilities_train_ood": [.10, .15, .50, .25],
                   "mixture_probabilities_val_test": [0., .20, .55, .25],
                   "charge_sampling": "balanced globally per split, independently shuffled",
                   "flat_cases": "Exact zero-smooth-phase cases occur only in train and hardware-held-out OOD; val/test use continuous positive amplitudes to avoid deterministic pure-image leakage."},
        "domain": {"seen_bounds": TRAIN_BOUNDS, "default_hardware_fraction_seen_splits": .25,
                   "constraints": "objective f-number strictly exceeds MLA f-number; beam diameter <= objective diameter",
                   "ood_interpolation": "unseen designs inside training parameter bounds",
                   "ood_extrapolation": "unseen designs with at least one parameter outside training bounds"},
        "physics": "Noiseless scalar coherent Gaussian beam; ideal achromatic vortex exp(i*q*theta); Zernike OPD wavelength scaling; incoherent spectral intensity sum; calibrated OpticalModel matrices.",
        "source_hashes": {"optics.py": _sha256(Path(__file__).resolve().parents[1] / "optics.py"),
                          "forward.py": _sha256(Path(__file__).with_name("forward.py")),
                          "data.py": _sha256(Path(__file__))},
        "splits": {},
    }
    _write_manifest(output, manifest)
    started = time.perf_counter()
    def report(message):
        if progress:
            progress(message)
    with torch.inference_mode():
        for split_code, (split, count) in enumerate(counts.items()):
            rng = np.random.default_rng(np.random.SeedSequence([seed, split_code, 913]))
            directory = output / split
            directory.mkdir()
            shapes = {"images": (count, 2, image_size, image_size), "hardware": (count, 8),
                      "coefficients": (count, 20), "charges": (count,), "hardware_id": (count,),
                      "sample_id": (count,), "smooth_ptp": (count,), "mixture_kind": (count,)}
            dtypes = {"images": "float16", "hardware": "float32", "coefficients": "float32",
                      "charges": "int64", "hardware_id": "int32", "sample_id": "int64",
                      "smooth_ptp": "float32", "mixture_kind": "uint8"}
            arrays = {name: np.lib.format.open_memmap(directory / f"{name}.npy", mode="w+",
                                                     dtype=dtypes[name], shape=shape)
                      for name, shape in shapes.items()}
            assignments = _hardware_assignments(rng, count, designs, split)
            charges = (np.arange(count) % 7).astype(np.int64)
            rng.shuffle(charges)
            arrays["hardware_id"][:] = assignments
            arrays["charges"][:] = charges
            arrays["sample_id"][:] = seed*1000000000 + split_code*100000000 + np.arange(count, dtype=np.int64)
            native_shapes = {}
            for hardware_id in np.unique(assignments):
                ids = np.flatnonzero(assignments == hardware_id)
                parameters = Parameters(**design_table[int(hardware_id)]["parameters"])
                reference = OpticalModel(parameters, pupil_resolution=pupil_resolution, camera_min=camera_min)
                model = TorchOpticalModel(reference, device=device, precision=precision)
                arrays["hardware"][ids] = parameters_to_hardware(parameters)
                native_shapes[str(int(hardware_id))] = [reference.n, reference.n]
                # Independent RNG per split/design makes labels invariant to
                # batching and to the device used for numerical propagation.
                label_rng = np.random.default_rng(np.random.SeedSequence([seed, split_code, int(hardware_id), 317]))
                coeff, ptp, mixture = _sample_coefficients(label_rng, len(ids), reference,
                                                         allow_flat=split not in ("val", "test"))
                arrays["coefficients"][ids] = coeff
                arrays["smooth_ptp"][ids] = ptp
                arrays["mixture_kind"][ids] = mixture
                for start in range(0, len(ids), batch_size):
                    selected = ids[start:start+batch_size]
                    raw = model.forward(coeff[start:start+batch_size], charges[selected])
                    processed = preprocess_images(raw, size=image_size)
                    arrays["images"][selected] = processed.to(dtype=torch.float16, device="cpu").numpy()
                del model
                report(f"{split}: hardware {hardware_id}, {len(ids)} samples complete")
            for array in arrays.values():
                array.flush()
            files = {name: {"file": f"{split}/{name}.npy", "shape": list(shapes[name]),
                            "dtype": dtypes[name], "sha256": _sha256(directory / f"{name}.npy")}
                     for name in ARRAY_NAMES}
            manifest["splits"][split] = {
                "count": count, "seed_sequence": [seed, split_code, 913], "files": files,
                "charge_counts": np.bincount(charges, minlength=7).tolist(),
                "mixture_counts": np.bincount(np.asarray(arrays["mixture_kind"]), minlength=4).tolist(),
                "hardware_counts": {str(int(key)): int(np.sum(assignments == key)) for key in np.unique(assignments)},
                "native_camera_shapes": native_shapes,
            }
            del arrays
            _write_manifest(output, manifest)
            report(f"{split}: {count} samples saved and hashed")
    fingerprint_content = {key: manifest[key] for key in
                           ("schema_version", "seed", "hardware_fields", "designs", "sampling",
                            "generation_precision", "preprocessing", "labels", "source_hashes", "splits")}
    manifest["dataset_sha256"] = hashlib.sha256(json.dumps(fingerprint_content, sort_keys=True).encode()).hexdigest()
    manifest["elapsed_seconds"] = time.perf_counter()-started
    manifest["status"] = "complete"
    _write_manifest(output, manifest)
    report(f"Complete: {sum(counts.values())} samples, dataset SHA256 {manifest['dataset_sha256']}")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="reference")
    for split in ("train", "val", "test", "ood"):
        parser.add_argument(f"--{split}", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--precision", choices=("float32", "float64"), default="float32")
    parser.add_argument("--pupil-resolution", type=int, default=80)
    parser.add_argument("--camera-min", type=int, default=192)
    parser.add_argument("--image-size", type=int, default=128)
    args = parser.parse_args(argv)
    counts = {key: getattr(args, key) if getattr(args, key) is not None else value
              for key, value in PROFILES[args.profile].items()}
    generate_dataset(args.output, **counts, seed=args.seed, device=args.device,
                     batch_size=args.batch_size, precision=args.precision, profile=args.profile,
                     pupil_resolution=args.pupil_resolution, camera_min=args.camera_min,
                     image_size=args.image_size, progress=lambda message: print(message, flush=True))


if __name__ == "__main__":
    main()
