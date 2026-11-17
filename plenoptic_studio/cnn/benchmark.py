"""Matched synthetic-camera comparisons; historical paper results are separate.

Run ``python -m plenoptic_studio.cnn.benchmark --help``. The geometric method
is paper-inspired, not a reproduction of Wu's experiment. Operation estimates
are deliberately partial and are not hardware-counter or total FLOP counts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np

from ..optics import OpticalModel, Parameters, phase_residual
from ..vortex_diagnostics import analyze_vortex_camera


def _cpu_model():
    if platform.system() == "Windows":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor()


def phase_metrics(truth, prediction, mask):
    """One circular-mean piston alignment; never fit gain, tilt or charge."""
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    mask = np.asarray(mask, dtype=bool)
    if truth.shape != prediction.shape or truth.shape != mask.shape:
        raise ValueError("Truth, prediction and comparison mask must have the same shape.")
    if not mask.any():
        return {"circular_rmse_rad": None, "samples": 0}
    if not np.isfinite(truth[mask]).all() or not np.isfinite(prediction[mask]).all():
        raise ValueError("Compared phase samples must be finite.")
    residual = phase_residual(truth, prediction, mask, wrapped=True)
    return {"circular_rmse_rad": float(np.sqrt(np.mean(residual[mask] ** 2))),
            "samples": int(mask.sum())}


def common_support(pupil_mask, declared_mask, method_outputs):
    """Intersect declared support and every successful method's finite support.

    A failed method makes the common comparison unavailable, rather than
    silently dropping that method and changing the comparison population.
    """
    pupil = np.asarray(pupil_mask, dtype=bool)
    result = pupil & np.asarray(declared_mask, dtype=bool)
    for output in method_outputs:
        if output.get("phase") is None or output.get("mask") is None:
            return np.zeros_like(pupil)
        phase, mask = np.asarray(output["phase"]), np.asarray(output["mask"], dtype=bool)
        if phase.shape != pupil.shape or mask.shape != pupil.shape:
            raise ValueError("Every method must return the common pupil grid.")
        result &= mask & np.isfinite(phase)
    return result


def geometric_cost(diagnostics):
    """Count dominant LSQR sparse-matvec work, excluding all other operations."""
    solves, total = {}, 0
    for name in ("global_lmse", "branchcut_lmse"):
        info = diagnostics[name]
        nnz = 2 * int(info["edge_count"]) + int(info["connected_components"])
        iterations = int(info["lsqr_iterations"])
        value = 4 * nnz * iterations
        solves[name] = {"matrix_nonzeros": nnz, "lsqr_iterations": iterations,
                        "estimated_dominant_spmv_flops": value}
        total += value
    return {"estimated_dominant_spmv_flops": total, "solves": solves,
            "scope": "Both global and branch-cut LSQR solves in the full diagnostic",
            "convention": "4 * matrix_nonzeros * iterations; two sparse matvecs per iteration, 2 real FLOPs per multiply-add",
            "excluded": "LSQR initialization/vector operations/norms/rotations, mapping/interpolation, smoothing, curl, circulation, sparse construction and all calibration",
            "total_flops": None, "total_flops_status": "not measured"}


class ForwardCostCounter:
    """Temporarily count successful forward calls made by one coherent inverse.

    For a complex dot product, multiply=6 and add=2 real FLOPs. Each n-by-n
    complex FFT uses the conventional approximate 5*n*n*log2(n*n) count.
    Four FFTs and three complex pointwise products occur per propagated field.
    These are analytic estimates of executed dominant propagation work only.
    """
    def __init__(self, model):
        self.model = model
        self.calls = self.derivative_calls = self.scalar_calls = 0
        self.fields_per_wavelength = 0

    def __enter__(self):
        self.had_override = "forward" in self.model.__dict__
        self.original = self.model.forward

        def counted(coefficients, derivatives=False, cancel=None, *, vortex_charge=None):
            output = self.original(coefficients, derivatives=derivatives,
                                   cancel=cancel, vortex_charge=vortex_charge)
            self.calls += 1
            self.derivative_calls += int(bool(derivatives))
            self.scalar_calls += int(not derivatives)
            self.fields_per_wavelength += 21 if derivatives else 1
            return output

        self.model.forward = counted
        return self

    def __exit__(self, *_):
        if self.had_override:
            self.model.forward = self.original
        else:
            del self.model.forward

    def result(self):
        n, p = self.model.n, self.model.pupil_resolution
        fields = self.fields_per_wavelength * len(self.model.wavelengths)
        matmul = fields * n * (p + n) * (8 * p - 2)
        fft = fields * 4 * 5 * n * n * np.log2(n * n)
        pointwise = fields * 3 * 6 * n * n
        return {"forward_calls": self.calls, "derivative_forward_calls": self.derivative_calls,
                "scalar_forward_calls": self.scalar_calls, "propagated_fields_including_spectral_nodes": fields,
                "estimated_complex_matmul_real_flops": int(matmul),
                "estimated_fft_real_flops": float(fft),
                "estimated_complex_pointwise_real_flops": int(pointwise),
                "estimated_dominant_propagation_flops": float(matmul + fft + pointwise),
                "convention": "complex multiply 6, complex add 2 real FLOPs; FFT estimate 5*N*log2(N) for N=n*n",
                "excluded": "optimizer and SVD/linear solves, geometric initializer, phase assembly/exponentials, derivative-field construction, image/Jacobian normalization, residuals and calibration",
                "total_flops": None, "total_flops_status": "not measured"}


def select_cases(dataset, splits, per_charge=1):
    """Select deterministically by sample ID; never select by inference quality."""
    if not isinstance(per_charge, int) or per_charge < 1:
        raise ValueError("per_charge must be a positive integer.")
    root = Path(dataset)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    designs = {int(d["hardware_id"]): d for d in manifest["designs"]}
    selected = []
    for split in splits:
        folder = root / split
        arrays = {key: np.load(folder / f"{key}.npy", mmap_mode="r", allow_pickle=False)
                  for key in ("coefficients", "charges", "hardware_id", "sample_id")}
        size = len(arrays["charges"])
        if any(len(a) != size for a in arrays.values()) or arrays["coefficients"].shape != (size, 20):
            raise ValueError(f"Inconsistent dataset arrays in {split}.")
        order = np.argsort(arrays["sample_id"], kind="stable")
        for charge in range(7):
            indices = [int(i) for i in order if int(arrays["charges"][i]) == charge][:per_charge]
            if len(indices) != per_charge:
                raise ValueError(f"{split} has fewer than {per_charge} examples of charge {charge}.")
            for index in indices:
                hardware_id = int(arrays["hardware_id"][index])
                if hardware_id not in designs:
                    raise ValueError(f"Missing full-precision hardware design {hardware_id}.")
                coefficients = np.asarray(arrays["coefficients"][index], dtype=float)
                if not np.isfinite(coefficients).all():
                    raise ValueError("Dataset coefficients must be finite.")
                selected.append({"case_id": f"{split}:{int(arrays['sample_id'][index])}",
                                 "split": split, "row_index": index,
                                 "sample_id": int(arrays["sample_id"][index]),
                                 "hardware_id": hardware_id, "input_charge": charge,
                                 "coefficients_rad": coefficients.tolist(),
                                 "parameters": dict(designs[hardware_id]["parameters"])})
    return manifest, selected


def _sync(device):
    if str(device).startswith("cuda"):
        import torch
        torch.cuda.synchronize(device)


def _measure(function, device="cpu", repeats=1):
    times, value = [], None
    for _ in range(repeats):
        _sync(device)
        start = time.perf_counter()
        value = function()
        _sync(device)
        times.append(1000 * (time.perf_counter() - start))
    return value, times


def _finite_json(value):
    if isinstance(value, dict):
        return {str(k): _finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return _finite_json(value.tolist())
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def summarize(cases):
    """Include unavailable charge predictions in accuracy's denominator."""
    groups = {}
    for case in cases:
        for method, result in case["methods"].items():
            for split in ("all", case["split"]):
                groups.setdefault((split, method), []).append((case, result))
    summary = []
    for (split, method), entries in sorted(groups.items()):
        times = [t for _, r in entries for t in r.get("latencies_ms", [])]
        common = [r["common_pupil_circular_rmse_rad"] for _, r in entries
                  if r.get("common_pupil_circular_rmse_rad") is not None]
        full = [r["method_support_circular_rmse_rad"] for _, r in entries
                if r.get("method_support_circular_rmse_rad") is not None]
        continuous_errors = [abs(r["continuous_charge"] - c["input_charge"]) for c, r in entries
                             if r.get("continuous_charge") is not None]
        valid_charge = sum(r.get("recovered_charge") is not None for _, r in entries)
        correct = sum(r.get("recovered_charge") == c["input_charge"] for c, r in entries)
        summary.append({"split": split, "method": method, "cases": len(entries),
                        "failed_cases": sum(bool(r.get("error")) for _, r in entries),
                        "iteration_limit_cases": sum(bool(r.get("iteration_limit_reached")) for _, r in entries),
                        "disconnected_support_cases": sum(bool(r.get("independent_component_offsets")) for _, r in entries),
                        "optimizer_unsuccessful_cases": sum(r.get("metadata", {}).get("optimizer_success") is False for _, r in entries),
                        "charge_available_cases": valid_charge,
                        "charge_correct_cases": correct,
                        "charge_accuracy_pct_all_cases": 100 * correct / len(entries),
                        "continuous_charge_mae": float(np.mean(continuous_errors)) if continuous_errors else None,
                        "continuous_charge_available_cases": len(continuous_errors),
                        "common_metric_cases": len(common),
                        "common_pupil_circular_rmse_mean_rad": float(np.mean(common)) if common else None,
                        "method_support_circular_rmse_mean_rad": float(np.mean(full)) if full else None,
                        "common_pupil_coverage_mean_pct": float(np.mean([c["common_pupil_coverage_pct"] for c, _ in entries])),
                        "latency_samples": len(times),
                        "latency_p50_ms": float(np.median(times)) if times else None,
                        "latency_p95_ms": float(np.percentile(times, 95)) if times else None})
    return summary


def _write_report(output, report):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report["summary"] = summarize(report["cases"])
    cleaned = _finite_json(report)
    temporary = output / "benchmark.json.tmp"
    temporary.write_text(json.dumps(cleaned, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(output / "benchmark.json")
    rows = []
    for case in cleaned["cases"]:
        for method, result in case["methods"].items():
            rows.append({"case_id": case["case_id"], "split": case["split"],
                         "hardware_id": case["hardware_id"], "input_charge": case["input_charge"],
                         "method": method, "recovered_charge": result.get("recovered_charge"),
                         "continuous_charge": result.get("continuous_charge"),
                         "common_pupil_circular_rmse_rad": result.get("common_pupil_circular_rmse_rad"),
                         "common_pupil_coverage_pct": case["common_pupil_coverage_pct"],
                         "method_support_circular_rmse_rad": result.get("method_support_circular_rmse_rad"),
                         "method_support_coverage_pct": result.get("method_support_coverage_pct"),
                         "latency_p50_ms": float(np.median(result["latencies_ms"])) if result.get("latencies_ms") else None,
                         "error": result.get("error")})
    if rows:
        with (output / "benchmark.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def run_benchmark(dataset, checkpoint, output, *, device="cpu", compare_devices=False,
                  per_charge=1, splits=("test", "ood_interpolation"), skip_coherent=False,
                  max_nfev=35, cnn_repeats=5, save_arrays=False):
    import torch
    from .inference import load_model
    from .model import complexity

    if cnn_repeats < 1 or max_nfev < 1:
        raise ValueError("cnn_repeats and max_nfev must be positive.")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    devices = [device]
    if compare_devices:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    manifest, selected = select_cases(dataset, splits, per_charge)
    sampling = manifest.get("sampling", {})
    resolution = int(sampling.get("pupil_resolution", 80))
    camera_min = int(sampling.get("camera_min", 192))
    predictors = {d: load_model(checkpoint, device=d) for d in devices}
    costs = {d: complexity(p.model) for d, p in predictors.items()}
    report = {"schema_version": 1, "completed": False,
              "dataset": str(Path(dataset).resolve()), "checkpoint": str(Path(checkpoint).resolve()),
              "checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
              "expected_cases": len(selected), "selection": "first sample IDs per split and charge, independent of quality",
              "platform": platform.platform(), "processor": platform.processor(),
              "cpu_model": _cpu_model(),
              "numpy_version": np.__version__, "torch_version": str(torch.__version__),
              "torch_cpu_threads": torch.get_num_threads(),
              "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              "devices": devices, "pupil_resolution": resolution, "camera_min": camera_min,
              "cnn_complexity": costs, "coherent_max_nfev": max_nfev,
              "input_scope": "Noiseless raw camera regenerated in NumPy float64 from stored float32 physical coefficients and full-precision manifest geometry. Identical raw input to every inverse; stored CNN training images were generated in float32.",
              "phase_metric": "Unweighted circular RMSE, one circular-mean global phase-offset alignment; no gain/tilt/sign/charge alignment. Same common support for every method.",
              "common_support": "Transmitted pupil excluding a fixed 2.5-pupil-pixel origin core, intersected with all methods' finite support. Failed method means no common metric. Report coverage.",
              "latency_scope": "Single-image reconstruction only; excludes image generation, model/checkpoint loading, calibration and metric/export. CNN includes preprocessing/transfers/network/phase assembly, warmed once per geometry. CPU coherent templates 0-6 precomputed outside timer. Geometry times full diagnostic, BOTH global and cut solves; those rows share one timing. Geometric repeated once per case; coherent once per case. CNN repeats reported per case. GPU synchronized.",
              "literature": {"Wu2015": {"url": "https://arxiv.org/pdf/1504.02503", "algorithm_cpu_ms": 3.1, "control_loop_ms": 13, "location": "author PDF page 7", "flops": None},
                             "Wu2016": {"url": "https://doi.org/10.1364/OL.41.003169", "latency_ms": None, "flops": None},
                             "note": "Historical experimental values are not directly comparable speedup denominators. NR means not reported. Local geometric diagnostic is paper-inspired; coherent fitting is a distinct inverse."},
              "cases": []}
    output = Path(output)
    _write_report(output, report)
    for number, source in enumerate(selected, 1):
        case = dict(source)
        print(f"[{number}/{len(selected)}] {case['case_id']} charge {case['input_charge']}", flush=True)
        parameters = Parameters(**{**case["parameters"], "vortex_charge": 0, "phase_ptp_rad": 0.0})
        model = OpticalModel(parameters, pupil_resolution=resolution, camera_min=camera_min)
        coefficients = np.r_[0.0, case["coefficients_rad"]]
        image = model.forward(coefficients, vortex_charge=case["input_charge"])
        truth = np.einsum("k,kij->ij", coefficients, model.basis) + case["input_charge"] * model.theta
        pupil = model.mask & ~model.vortex_center
        xx, yy = np.meshgrid(model.axis, model.axis)
        declared = pupil & (np.hypot(xx, yy) >= 2.5 * (model.axis[1] - model.axis[0]))
        case["camera_shape"] = list(image.shape)
        case["raw_camera_sha256"] = hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()
        case["model_warnings"] = list(model.warnings)
        edge = np.ones(image.shape, dtype=bool)
        edge[5:-5, 5:-5] = False
        case["camera_edge_energy_fraction"] = float(image[edge].sum())
        methods, arrays = {}, {}
        for d, predictor in predictors.items():
            name = f"cnn_{d}"
            try:
                predictor.predict_image(image, parameters, pupil_resolution=resolution)
                prediction, times = _measure(lambda: predictor.predict_image(image, parameters, pupil_resolution=resolution), d, cnn_repeats)
                methods[name] = {"recovered_charge": int(prediction.vortex_charge), "latencies_ms": times,
                                 "charge_source": "CNN seven-class argmax",
                                 "metadata": prediction.metadata, "cost": costs[d]}
                arrays[name] = {"phase": prediction.phase, "mask": prediction.mask}
            except Exception as exc:
                methods[name], arrays[name] = {"error": f"{type(exc).__name__}: {exc}"}, {}
        try:
            geometric, times = _measure(lambda: analyze_vortex_camera(model, image))
            diagnostic = geometric["diagnostics"]
            cost = geometric_cost(diagnostic)
            for key, phase_key, solve_key in (("geometric_branchcut_cpu", "phase_branchcut", "branchcut_lmse"),
                                              ("geometric_global_cpu", "phase_lmse", "global_lmse")):
                methods[key] = {"recovered_charge": diagnostic["nearest_integer_charge"],
                                "continuous_charge": diagnostic["circulation_charge_estimate"],
                                "charge_source": "Shared measured-gradient circulation, not winding computed from this reconstructed phase",
                                "latencies_ms": times, "shared_timing_group": "full_geometric_diagnostic",
                                "metadata": diagnostic, "cost": cost,
                                "independent_component_offsets": diagnostic[solve_key]["connected_components"] > 1,
                                "iteration_limit_reached": diagnostic[solve_key]["lsqr_stop_code"] == 7}
                arrays[key] = {"phase": geometric[phase_key], "mask": geometric["valid_mask"]}
        except Exception as exc:
            for key in ("geometric_branchcut_cpu", "geometric_global_cpu"):
                methods[key], arrays[key] = {"error": f"{type(exc).__name__}: {exc}"}, {}
        if not skip_coherent:
            name = "coherent_nonlinear_cpu"
            try:
                calibration_start = time.perf_counter()
                for charge in range(7):
                    model._reference_images[charge] = model.forward(np.zeros(20), vortex_charge=charge)
                calibration_ms = 1000 * (time.perf_counter() - calibration_start)
                with ForwardCostCounter(model) as counter:
                    (phase, _, info), times = _measure(lambda: model.reconstruct(image, max_nfev=max_nfev, charge_candidates=tuple(range(7))))
                methods[name] = {"recovered_charge": int(info["recovered_vortex_charge"]),
                                 "charge_source": "Image-only discrete search over all charges 0-6",
                                 "latencies_ms": times, "metadata": info,
                                 "offline_template_calibration_ms": calibration_ms, "cost": counter.result()}
                arrays[name] = {"phase": phase, "mask": pupil}
            except Exception as exc:
                methods[name], arrays[name] = {"error": f"{type(exc).__name__}: {exc}"}, {}
        common = common_support(pupil, declared, arrays.values())
        case["common_pupil_coverage_pct"] = 100 * float(common.sum()) / int(pupil.sum())
        for name, result in methods.items():
            data = arrays[name]
            if data.get("phase") is not None:
                full_mask = pupil & np.asarray(data["mask"], dtype=bool) & np.isfinite(data["phase"])
                result["method_support_circular_rmse_rad"] = phase_metrics(truth, data["phase"], full_mask)["circular_rmse_rad"]
                result["method_support_coverage_pct"] = 100 * float(full_mask.sum()) / int(pupil.sum())
                result["common_pupil_circular_rmse_rad"] = phase_metrics(truth, data["phase"], common)["circular_rmse_rad"]
            else:
                result["common_pupil_circular_rmse_rad"] = None
            result["charge_correct"] = result.get("recovered_charge") == case["input_charge"]
        case["methods"] = methods
        report["cases"].append(case)
        if save_arrays:
            saved = {"camera": image, "truth_phase": truth, "pupil_mask": pupil, "common_mask": common}
            for name, data in arrays.items():
                if data.get("phase") is not None:
                    saved[name + "_phase"] = data["phase"]
                    saved[name + "_mask"] = data["mask"]
            np.savez_compressed(output / (case["case_id"].replace(":", "_") + ".npz"), **saved)
        _write_report(output, report)
    report["completed"] = True
    _write_report(output, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--compare-devices", action="store_true", help="Measure CPU and CUDA CNN if available")
    parser.add_argument("--per-charge", type=int, default=1)
    parser.add_argument("--splits", nargs="+", default=["test", "ood_interpolation"])
    parser.add_argument("--skip-coherent", action="store_true")
    parser.add_argument("--max-nfev", type=int, default=35)
    parser.add_argument("--cnn-repeats", type=int, default=5)
    parser.add_argument("--save-arrays", action="store_true")
    args = parser.parse_args(argv)
    run_benchmark(**vars(args))


if __name__ == "__main__":
    main()
