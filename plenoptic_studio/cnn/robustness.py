"""Fixed held-out checks for pupil-grid refinement and photon-counting noise.

This module only evaluates a frozen checkpoint. It does not train, tune, select
models, or normalize physical coefficients separately on different pupil grids.
One refinement and a simple Poisson model do not establish convergence or
performance on an experimental detector.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np

from ..optics import OpticalModel, Parameters, _azimuth, _pupil_grid, phase_residual


CONDITIONS = ("noiseless_pupil80", "noiseless_pupil120", "poisson_1e6", "poisson_1e5")
LIMITATIONS = (
    "This is a fixed small stratified subset of held-out synthetic test cases, not a new training set.",
    "Only pupil sampling is refined from 80 to 120. Camera pixels, propagation window, lens model and spectral quadrature are unchanged; this is not a complete convergence study.",
    "Poisson counts are applied to the normalized simulated intensity with expected total counts 1e6 or 1e5. No read noise, background, saturation, calibration error or experimental detector response is modeled.",
    "Physical Zernike coefficients and integer charge are preserved across grids; phase peak-to-peak is never renormalized.",
)


def _coefficient_vector(coefficients):
    coefficients = np.asarray(coefficients, dtype=float)
    if coefficients.shape != (20,) or not np.isfinite(coefficients).all():
        raise ValueError("Expected twenty finite physical Noll j2..21 coefficients in radians.")
    return coefficients.copy()


def phase_on_grid(parameters, coefficients, charge, resolution=80):
    """Evaluate the same physical coefficients on a specified grid, without PTP scaling."""
    coefficients = _coefficient_vector(coefficients)
    if charge != int(charge) or not 0 <= charge <= 6:
        raise ValueError("Charge must be an integer0..6.")
    axis, mask, _, basis = _pupil_grid(parameters.beam_diameter_mm,
                                     parameters.objective_diameter_mm, resolution)
    theta, center = _azimuth(axis)
    mask = mask.copy()
    if charge:
        mask[center] = False
    phase = np.einsum("k,kij->ij", coefficients, basis[1:]) + int(charge)*theta
    phase[mask] -= phase[mask].mean()
    phase[~mask] = 0
    return phase, mask


def modal_metrics(parameters, true_coefficients, true_charge, predicted_coefficients,
                  predicted_charge, resolution=80):
    """Circular phase error including charge mistakes, on one common metric grid."""
    truth_coeff = _coefficient_vector(true_coefficients)
    predicted_coeff = _coefficient_vector(predicted_coefficients)
    truth, truth_mask = phase_on_grid(parameters, truth_coeff, true_charge, resolution)
    prediction, predicted_mask = phase_on_grid(parameters, predicted_coeff, predicted_charge, resolution)
    mask = truth_mask & predicted_mask
    residual = phase_residual(truth, prediction, mask, wrapped=True)
    rmse = float(np.sqrt(np.mean(residual[mask]**2)))
    return {"charge_correct": bool(int(true_charge) == int(predicted_charge)),
            "circular_rmse_rad": rmse,
            "circular_score_percent": float(100*max(0, 1-rmse/np.pi)),
            "coefficient_rmse_rad": float(np.sqrt(np.mean((predicted_coeff-truth_coeff)**2))),
            "metric_pupil_samples": int(mask.sum())}


def poisson_observation(image, photons, seed):
    """Draw independent Poisson pixel counts, then normalize by detected total.

    seed may be an integer or a deterministic SeedSequence. Return both the
    observation and the realized count total; never substitute the clean image
    when a low-flux realization happens to contain no photons.
    """
    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or not np.isfinite(image).all() or np.any(image < 0) or image.sum() <= 0:
        raise ValueError("Intensity must be finite, nonnegative, two-dimensional, and nonempty.")
    if not np.isfinite(photons) or photons <= 0:
        raise ValueError("Expected photon count must be finite and positive.")
    rng = np.random.default_rng(seed)
    counts = rng.poisson(image/image.sum()*float(photons))
    detected = int(counts.sum())
    if detected == 0:
        raise ValueError("The Poisson realization contains zero detected photons.")
    return counts.astype(float)/detected, detected


def generate_camera_pair(parameters, coefficients, charge, *, base_resolution=80,
                         refined_resolution=120, camera_min=192, model_cache=None):
    """Generate paired camera observations using identical physical coefficients."""
    coefficients = _coefficient_vector(coefficients)
    physical = replace(parameters, phase_ptp_rad=0., vortex_charge=0)
    cache = {} if model_cache is None else model_cache
    images = []
    for resolution in (base_resolution, refined_resolution):
        key = (physical, resolution, camera_min)
        if key not in cache:
            cache[key] = OpticalModel(physical, pupil_resolution=resolution, camera_min=camera_min)
        images.append(cache[key].forward(coefficients, vortex_charge=int(charge)))
    if images[0].shape != images[1].shape:
        raise ValueError("Pupil refinement must leave the physical camera grid unchanged.")
    return tuple(images)


def _select_test_cases(dataset, per_charge):
    # Reuse selection code whose ordering is independent of prediction quality.
    from .benchmark import select_cases
    manifest, cases = select_cases(dataset, ("test",), per_charge=per_charge)
    if manifest.get("status") != "complete":
        raise ValueError("Robustness evaluation requires a completed dataset manifest.")
    if manifest.get("sampling", {}).get("pupil_resolution") != 80:
        raise ValueError("This declared robustness protocol requires an 80-sample training pupil.")
    training_ids = np.load(Path(dataset) / "train" / "sample_id.npy", allow_pickle=False)
    selected_ids = np.asarray([case["sample_id"] for case in cases], dtype=np.int64)
    if len(np.unique(selected_ids)) != len(selected_ids) or np.isin(selected_ids, training_ids).any():
        raise ValueError("Robustness cases must have unique IDs disjoint from the training split.")
    return manifest, cases


def _summarize(rows):
    error = np.asarray([row["circular_rmse_rad"] for row in rows])
    return {"samples": len(rows),
            "charge_accuracy": float(np.mean([row["charge_correct"] for row in rows])),
            "mean_circular_rmse_rad": float(error.mean()),
            "median_circular_rmse_rad": float(np.median(error)),
            "p95_circular_rmse_rad": float(np.percentile(error, 95)),
            "mean_circular_score_percent": float(np.mean([row["circular_score_percent"] for row in rows])),
            "mean_coefficient_rmse_rad": float(np.mean([row["coefficient_rmse_rad"] for row in rows]))}


def run_robustness(dataset, checkpoint, output, *, per_charge=5, device="cpu",
                   seed=20261119, progress=print):
    """Evaluate four prespecified conditions on the same frozen held-out cases."""
    import torch
    from .inference import load_model
    dataset, checkpoint, output = Path(dataset), Path(checkpoint), Path(output)
    manifest, cases = _select_test_cases(dataset, per_charge)
    predictor = load_model(checkpoint, device=device)
    output.mkdir(parents=True, exist_ok=True)
    camera_min = int(manifest["sampling"]["camera_min"])
    rows = {name: [] for name in CONDITIONS}
    cache = {}
    started = time.perf_counter()
    for index, case in enumerate(cases):
        # Parameters passed into prediction contain only physical calibration;
        # generation-only fields are explicitly zero even before the adapter.
        parameters = Parameters(**case["parameters"], phase_ptp_rad=0., vortex_charge=0)
        coefficients = np.asarray(case["coefficients_rad"], dtype=float)
        charge = int(case["input_charge"])
        base, refined = generate_camera_pair(parameters, coefficients, charge,
                                              camera_min=camera_min, model_cache=cache)
        observations = {"noiseless_pupil80": (base, None), "noiseless_pupil120": (refined, None)}
        seed_records = {}
        for code, photons in enumerate((1000000, 100000), 1):
            name = "poisson_1e6" if photons == 1000000 else "poisson_1e5"
            sample_id = int(case["sample_id"])
            entropy = [seed, sample_id & 0xffffffff, sample_id >> 32, code]
            observations[name] = poisson_observation(base, photons, np.random.SeedSequence(entropy))
            seed_records[name] = entropy
        for name, (observation, detected) in observations.items():
            prediction = predictor.predict_image(observation, parameters, pupil_resolution=80)
            metrics = modal_metrics(parameters, coefficients, charge, prediction.coefficients,
                                    prediction.vortex_charge, resolution=80)
            rows[name].append({"sample_id": case["sample_id"], "hardware_id": case["hardware_id"],
                               "true_charge": charge, "predicted_charge": prediction.vortex_charge,
                               "charge_confidence": prediction.metadata["cnn_charge_confidence"],
                               "camera_relative_l2_change": float(np.linalg.norm(observation-base)/np.linalg.norm(base)),
                               "detected_photons": detected, "noise_seed_sequence": seed_records.get(name),
                               **metrics})
        if progress:
            progress(f"Robustness {index+1}/{len(cases)}: sample {case['sample_id']}, charge {charge}")
    report = {
        "schema_version": 1, "checkpoint_sha256": predictor.checkpoint_sha256,
        "dataset_sha256": manifest["dataset_sha256"],
        "dataset_manifest_sha256": hashlib.sha256((dataset / "manifest.json").read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "protocol": {"selection": "First per-charge test sample IDs in ascending order, fixed before inference",
                     "per_charge": per_charge, "sample_count": len(cases), "seed": seed,
                     "training_ID_overlap": 0, "generation_pupil_resolutions": [80, 120],
                     "metric_pupil_resolution": 80, "camera_min": camera_min,
                     "photon_counts": [1000000, 100000], "coefficient_renormalization": False,
                     "model_training_or_selection": False},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "torch": str(torch.__version__), "device": str(device)},
        "metric": "Circular phase RMSE after one global circular-mean phase alignment on the same 80x80 pupil; includes charge errors, with no amplitude, tilt or charge fitting.",
        "limitations": list(LIMITATIONS), "selected_cases": cases,
        "conditions": {name: {**_summarize(condition_rows), "rows": condition_rows}
                       for name, condition_rows in rows.items()},
        "elapsed_seconds": time.perf_counter()-started,
    }
    (output / "robustness.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-charge", type=int, default=5)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.per_charge < 1 or args.threads < 1 or args.seed < 0:
        parser.error("per-charge and threads must be positive; seed must be nonnegative.")
    import torch
    torch.set_num_threads(args.threads)
    report = run_robustness(args.dataset, args.checkpoint, args.output,
                            per_charge=args.per_charge, device=args.device, seed=args.seed,
                            progress=lambda message: print(message, flush=True))
    for name, values in report["conditions"].items():
        print(name, {key: value for key, value in values.items() if key != "rows"}, flush=True)


if __name__ == "__main__":
    main()
