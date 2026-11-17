"""Regenerate documented CNN results from measured run artifacts only.

No inference, training, or benchmark is performed here. Missing measurements
remain explicitly pending, so the report can be refreshed as runs finish.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path, PureWindowsPath
import platform
import re

import numpy as np


SPLITS = ("test", "ood_interpolation", "ood_extrapolation")
SPLIT_LABELS = {"test": "Seen hardware / new phase", "ood_interpolation": "Unseen hardware / in range",
                "ood_extrapolation": "Unseen hardware / extrapolation"}
COLORS = ("#176A9C", "#D38721", "#AE3E54")
METHOD_LABELS = {"cnn_cpu": "CNN CPU", "cnn_cuda": "CNN GPU",
                 "geometric_branchcut_cpu": "Geometric cut CPU",
                 "geometric_global_cpu": "Global LMSE CPU",
                 "coherent_nonlinear_cpu": "Coherent fit CPU"}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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


def _sanitize(value, roots):
    if isinstance(value, dict):
        return {str(k): _sanitize(v, roots) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v, roots) for v in value]
    if isinstance(value, str):
        for root, label in roots:
            for prefix in (str(root), str(root).replace("\\", "/")):
                value = value.replace(prefix, label)
        if re.match(r"^[A-Za-z]:[\\/]", value):
            return "<local>/" + PureWindowsPath(value).name
        if value.startswith("/") and not value.startswith("//"):
            return "<local>/" + Path(value).name
    return value


def _dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _csv_gzip(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as zipped:
            with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows({k: json.dumps(v) if isinstance(v, (dict, list)) else v
                                 for k, v in row.items()} for row in rows)


def _compact_evaluation(data, output, prefix, roots):
    result = copy.deepcopy(data)
    for split, value in result.get("splits", {}).items():
        rows = value.pop("rows", [])
        filename = f"{prefix}_{split}_rows.csv.gz"
        _csv_gzip(output / filename, rows)
        if rows:
            value["case_rows_file"] = filename
    _dump(output / f"{prefix}_summary.json", _sanitize(result, roots))


def _num(value, digits=4):
    if value is None:
        return "NR"
    if 0 < abs(value) < 10 ** -digits:
        return f"{value:.2e}"
    return f"{value:.{digits}f}"


def _table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |"] +
                     ["| " + " | ".join(str(v) for v in row) + " |" for row in rows])


def _save(fig, output, name, assets):
    fig.savefig(output / name, dpi=170, facecolor="white", bbox_inches="tight")
    assets.append(name)
    import matplotlib.pyplot as plt
    plt.close(fig)


def _learning_plot(histories, output, assets):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout="constrained")
    for architecture in ("tiny", "compact", "residual"):
        history = histories.get("search_" + architecture, [])
        if history:
            axes[0].plot([r["epoch"] for r in history], [r["validation_circular_rmse_rad"] for r in history], label=architecture)
    axes[0].set_title("Pilot search: validation only")
    axes[0].set_ylabel("Mean circular phase RMSE (rad)")
    for key, label, color in (("final", "Hardware conditioned", COLORS[0]),
                              ("ablation", "No hardware inputs", COLORS[1])):
        history = histories.get(key, [])
        if history:
            epochs = [r["epoch"] for r in history]
            axes[1].plot(epochs, [r["validation_circular_rmse_rad"] for r in history], color=color, label=label)
            axes[2].plot(epochs, [r["train_loss"] for r in history], color=color, label=label)
    axes[1].set_title("Final-data validation")
    axes[1].set_ylabel("Mean circular phase RMSE (rad)")
    axes[2].set_title("Training objective")
    axes[2].set_ylabel("Composite training loss")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=.2)
        if ax.lines:
            ax.legend(fontsize=8)
    fig.suptitle("Architecture selection and training — pilot and final datasets are distinct", fontsize=13)
    _save(fig, output, "learning_curves.png", assets)


def _hardware_plot(evaluation, output, assets):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(17, 7), layout="constrained")
    for column, (split, color) in enumerate(zip(SPLITS, COLORS)):
        by_hardware = evaluation["splits"][split]["by_hardware"]
        ids = sorted(by_hardware, key=int)
        values = [by_hardware[i] for i in ids]
        positions = np.arange(len(ids))
        axes[0, column].bar(positions, [v["mean_circular_rmse_rad"] for v in values], color=color)
        axes[1, column].bar(positions, [100 * v["accuracy"] for v in values], color=color)
        axes[0, column].set_title(SPLIT_LABELS[split], fontsize=11)
        for row in range(2):
            ax = axes[row, column]
            ax.set_xticks(positions, ids, rotation=90 if len(ids) > 10 else 0, fontsize=7)
            ax.grid(axis="y", alpha=.2)
            ax.set_axisbelow(True)
            ax.set_xlabel("Hardware design ID")
        axes[0, column].set_ylim(0, 1.8)
        axes[1, column].set_ylim(0, 105)
    axes[0, 0].set_ylabel("Mean circular RMSE (rad)")
    axes[1, 0].set_ylabel("Exact charge accuracy (%)")
    fig.suptitle("Per-design results expose failures hidden by averages", fontsize=14)
    _save(fig, output, "hardware_generalization.png", assets)


def _confusions(evaluation, output, assets):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for ax, split in zip(axes, SPLITS):
        counts = np.asarray(evaluation["splits"][split]["charge_confusion_matrix"])
        percent = 100 * counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        image = ax.imshow(percent, vmin=0, vmax=100, cmap="Blues")
        for row, column in zip(*np.nonzero(counts)):
            value = percent[row, column]
            ax.text(column, row, f"{value:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if value > 55 else "#222222")
        ax.set(xticks=range(7), yticks=range(7), xlabel="Predicted charge", ylabel="True charge")
        ax.set_title(SPLIT_LABELS[split], fontsize=10)
    fig.colorbar(image, ax=axes, label="Percent within each true-charge row", shrink=.8)
    fig.suptitle("Charge confusion matrices — numbers are row percentages", fontsize=13)
    _save(fig, output, "charge_confusion.png", assets)


def _ablation_plot(evaluation, ablation, output, assets):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    x = np.arange(3)
    for shift, data, label, color in ((-.18, evaluation, "Hardware conditioned", COLORS[0]),
                                      (.18, ablation, "No hardware inputs", COLORS[1])):
        values = [data["splits"][s] for s in SPLITS]
        axes[0].bar(x + shift, [v["mean_circular_rmse_rad"] for v in values], width=.36, label=label, color=color)
        axes[1].bar(x + shift, [100 * v["charge_accuracy"] for v in values], width=.36, label=label, color=color)
    for ax in axes:
        ax.set_xticks(x, ["Seen hardware", "Unseen in-range", "Extrapolation"])
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Mean circular RMSE (rad)")
    axes[1].set_ylabel("Exact charge accuracy (%)")
    axes[1].set_ylim(0, 105)
    fig.suptitle("Hardware-input ablation on identical evaluation cases", fontsize=13)
    _save(fig, output, "hardware_ablation.png", assets)


def _robustness_plot(robustness, output, assets):
    import matplotlib.pyplot as plt
    names = list(robustness["conditions"])
    values = [robustness["conditions"][name] for name in names]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    labels = [name.replace("noiseless_", "No noise\n").replace("poisson_", "Poisson\n") for name in names]
    x = np.arange(len(names))
    axes[0].bar(x - .18, [v["mean_circular_rmse_rad"] for v in values], width=.36, label="Mean", color=COLORS[0])
    axes[0].bar(x + .18, [v["p95_circular_rmse_rad"] for v in values], width=.36, label="95th percentile", color=COLORS[1])
    axes[1].bar(x, [100 * v["charge_accuracy"] for v in values], color=COLORS[0])
    axes[0].set_ylabel("Circular phase RMSE (rad)")
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel("Exact charge accuracy (%)")
    axes[1].set_ylim(0, 105)
    for ax in axes:
        ax.set_xticks(x, labels, fontsize=9)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle(f"Fixed held-out robustness subset: {robustness['protocol']['sample_count']} images", fontsize=13)
    _save(fig, output, "robustness.png", assets)


def _benchmark_plot(benchmark, output, assets):
    import matplotlib.pyplot as plt
    values = [r for r in benchmark["summary"] if r["split"] == "all"]
    if not values:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    x = np.arange(len(values))
    labels = [METHOD_LABELS.get(v["method"], v["method"]).replace(" ", "\n") for v in values]
    phases = [np.nan if v["common_pupil_circular_rmse_mean_rad"] is None else v["common_pupil_circular_rmse_mean_rad"] for v in values]
    times = [np.nan if v["latency_p50_ms"] is None else v["latency_p50_ms"] for v in values]
    axes[0].bar(x, phases, color=COLORS[0])
    axes[1].bar(x, times, color=COLORS[1])
    axes[0].set_ylabel("Common-support mean circular RMSE (rad)")
    axes[1].set_ylabel("Median reconstruction latency (ms; log scale)")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xticks(x, labels, fontsize=8)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle("Matched small subset — geometric rows share one full-diagnostic timing", fontsize=12)
    _save(fig, output, "matched_benchmark.png", assets)


def _phase_examples(benchmark, runs, output, assets):
    import matplotlib.pyplot as plt
    from ..optics import phase_residual
    for split in ("test", "ood_interpolation"):
        # Predeclared example: first selected charge-4 case, never best/worst by error.
        matches = [c for c in benchmark["cases"] if c["split"] == split and c["input_charge"] == 4]
        if not matches:
            continue
        case = matches[0]
        path = runs / "benchmark" / (case["case_id"].replace(":", "_") + ".npz")
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as data:
            truth, common, pupil = data["truth_phase"], data["common_mask"], data["pupil_mask"]
            cnn = "cnn_cpu" if "cnn_cpu_phase" in data.files else "cnn_cuda"
            names = [cnn, "geometric_branchcut_cpu", "geometric_global_cpu", "coherent_nonlinear_cpu"]
            fig, axes = plt.subplots(2, 6, figsize=(17, 6), layout="constrained")
            axes[0, 0].imshow(np.log1p(data["camera"] / data["camera"].mean()), cmap="magma", origin="lower")
            axes[0, 0].set_title("Camera: log(1 + I/mean I)", fontsize=9)
            phase_image = axes[0, 1].imshow(np.ma.array(np.angle(np.exp(1j * truth)), mask=~pupil), cmap="twilight", vmin=-np.pi, vmax=np.pi, origin="lower")
            axes[0, 1].set_title("Input wrapped phase", fontsize=9)
            axes[1, 0].axis("off")
            axes[1, 0].text(.02, .85, f"Charge: {case['input_charge']}\nHardware: {case['hardware_id']}\nCommon coverage:\n{case['common_pupil_coverage_pct']:.1f}%\n\nFirst selected q=4 case\nNo quality-based selection", transform=axes[1, 0].transAxes, va="top", fontsize=10)
            axes[1, 1].imshow(common, cmap="Greys", vmin=0, vmax=1, origin="lower")
            axes[1, 1].set_title("Common evaluation mask", fontsize=9)
            residual_image = None
            for column, name in enumerate(names, 2):
                if name + "_phase" not in data.files:
                    for ax in axes[:, column]:
                        ax.axis("off")
                        ax.text(.5, .5, "Unavailable", ha="center", va="center")
                    continue
                prediction, support = data[name + "_phase"], data[name + "_mask"]
                residual = phase_residual(truth, prediction, common, wrapped=True) if common.any() else np.zeros_like(truth)
                values = (prediction - truth)[common]
                phasor = np.mean(np.exp(1j * values)) if len(values) else 0
                offset = float(np.angle(phasor)) if abs(phasor) > 1e-12 else 0
                aligned = np.angle(np.exp(1j * (prediction - offset)))
                axes[0, column].imshow(np.ma.array(aligned, mask=~support), cmap="twilight", vmin=-np.pi, vmax=np.pi, origin="lower")
                result = case["methods"][name]
                charge_label = "circulation q=" if name.startswith("geometric") else "q="
                axes[0, column].set_title(f"{METHOD_LABELS.get(name, name)}\n{charge_label}{result.get('recovered_charge', 'NR')}", fontsize=9)
                residual_image = axes[1, column].imshow(np.ma.array(residual, mask=~common), cmap="RdBu_r", vmin=-np.pi, vmax=np.pi, origin="lower")
                axes[1, column].set_title("Circular residual\nRMSE " + _num(result.get("common_pupil_circular_rmse_rad"), 3) + " rad", fontsize=9)
            for ax in axes.flat:
                ax.set_xticks([])
                ax.set_yticks([])
            fig.colorbar(phase_image, ax=list(axes[0, 1:]), label="Phase (rad)", shrink=.65)
            if residual_image is not None:
                fig.colorbar(residual_image, ax=list(axes[1, 2:]), label="Residual (rad)", shrink=.65)
            fig.suptitle(f"{SPLIT_LABELS[split]} · {case['case_id']}\nPrediction colors aligned by one common-mask global phase offset; no charge fitting", fontsize=12)
            _save(fig, output, f"phase_example_{split}.png", assets)


def generate_report(runs, dataset, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    runs, dataset, output = Path(runs).resolve(), Path(dataset).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    roots = [(runs, "runs"), (dataset, "dataset"), (Path(__file__).resolve().parents[2], "repository")]
    sources, pending, histories, assets = {}, [], {}, []
    report_environment = {"platform": platform.platform(), "cpu_model": _cpu_model(),
                          "cpu_source": "report host Windows registry or platform.processor"}

    def read(path, name, required=False):
        if not path.is_file():
            if required:
                raise FileNotFoundError(path)
            pending.append(name)
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            if required:
                raise
            pending.append(name + " (file currently incomplete)")
            return None
        sources[name] = {"path": _sanitize(str(path), roots), "sha256": _sha(path)}
        return data

    manifest = read(dataset / "manifest.json", "dataset_manifest", required=True)
    evaluation = read(runs / "evaluation" / "evaluation.json", "evaluation", required=True)
    final = read(runs / "final" / "training_summary.json", "final_training", required=True)
    search = read(runs / "search" / "search.json", "architecture_search", required=True)
    ablation = read(runs / "ablation_evaluation" / "evaluation.json", "ablation_evaluation")
    ablation_training = read(runs / "ablation" / "training_summary.json", "ablation_training")
    robustness = read(runs / "robustness" / "robustness.json", "robustness")
    benchmark = read(runs / "benchmark" / "benchmark.json", "matched_benchmark")
    manifest_hash = sources["dataset_manifest"]["sha256"]
    for name, data in (("evaluation", evaluation), ("ablation", ablation), ("robustness", robustness)):
        if data and data.get("dataset_manifest_sha256") != manifest_hash:
            raise ValueError(f"{name} manifest hash does not match the supplied dataset.")
    for name, data in (("robustness", robustness), ("benchmark", benchmark)):
        if data and data.get("checkpoint_sha256") != evaluation["checkpoint_sha256"]:
            raise ValueError(f"{name} checkpoint differs from the evaluated model.")
    if final["training"]["dataset_manifest_sha256"] != manifest_hash:
        raise ValueError("Final training and evaluation use different dataset manifests.")
    if benchmark and not benchmark.get("completed"):
        pending.append("matched_benchmark completion")
    for key, folder in (("final", runs / "final"), ("ablation", runs / "ablation"),
                        *(("search_" + a, runs / "search" / a) for a in ("tiny", "compact", "residual"))):
        history = read(folder / "history.json", key + "_history")
        if history:
            histories[key] = history
            _dump(output / (key + "_history.json"), _sanitize(history, roots))
    for name, data in (("dataset_manifest", manifest), ("architecture_search", search),
                       ("final_training", final), ("ablation_training", ablation_training),
                       ("matched_benchmark", benchmark)):
        if data:
            _dump(output / (name + ".json"), _sanitize(data, roots))
    _compact_evaluation(evaluation, output, "evaluation", roots)
    if ablation:
        _compact_evaluation(ablation, output, "ablation_evaluation", roots)
    if robustness:
        compact = copy.deepcopy(robustness)
        for name, condition in compact["conditions"].items():
            rows = condition.pop("rows", [])
            filename = f"robustness_{name}_rows.csv.gz"
            _csv_gzip(output / filename, rows)
            condition["case_rows_file"] = filename
        _dump(output / "robustness_summary.json", _sanitize(compact, roots))
    _learning_plot(histories, output, assets)
    _hardware_plot(evaluation, output, assets)
    _confusions(evaluation, output, assets)
    if ablation:
        _ablation_plot(evaluation, ablation, output, assets)
    if robustness:
        _robustness_plot(robustness, output, assets)
    if benchmark:
        _benchmark_plot(benchmark, output, assets)
        _phase_examples(benchmark, runs, output, assets)

    metrics_rows = []
    for split in SPLITS:
        s = evaluation["splits"][split]
        metrics_rows.append([SPLIT_LABELS[split], f"{s['samples']:,}", _num(s["mean_circular_rmse_rad"]),
                             _num(s["p95_circular_rmse_rad"]), f"{100*s['charge_accuracy']:.2f}%"])
    metrics_table = _table(["Evaluation set", "Images", "Mean circular RMSE (rad)", "95th percentile (rad)", "Exact charge accuracy"], metrics_rows)
    worst = []
    for split in SPLITS[1:]:
        hardware_id, values = min(evaluation["splits"][split]["by_hardware"].items(), key=lambda pair: pair[1]["accuracy"])
        worst.append(f"{SPLIT_LABELS[split]} design {hardware_id}: **{100*values['accuracy']:.1f}%** charge accuracy and **{values['mean_circular_rmse_rad']:.4f} rad** mean RMSE ({values['count']} cases).")
    domain_note = ("Hardware generalization is limited: these are synthetic results, not a guarantee for arbitrary sensor settings or experimental data. "
                   "The OOD splits include 10% pure-vortex/flat examples, while seen-hardware validation/test omit exact pure cases to avoid deterministic-image leakage. "
                   "Thus seen-to-OOD changes also include a mixture-distribution change and do not isolate hardware alone.")
    c = evaluation["complexity"]
    status = "Complete" if not pending else "Partial — pending: " + ", ".join(pending)
    md = ["# Measured CNN reconstruction results", "", f"Report status: **{status}**.", "",
          "The trained network performs well on new phase samples at known hardware settings, but some unseen sensor designs fail strongly. No experimental superiority over the Wu papers is established.", "",
          "## Held-out evaluation", "", metrics_table, "", domain_note, "", *["- " + s for s in worst], "",
          "Circular RMSE uses one global circular-mean phase-offset alignment on the full 80×80 transmitted pupil and includes charge mistakes. It does not fit gain, tilt, sign or charge to the truth. Charge accuracy is a separate integer classification metric. The optional display similarity score is not a correlation or classification accuracy.", "",
          "![Results by hardware design](hardware_generalization.png)", "", "![Charge confusion matrices](charge_confusion.png)", "",
          "## Data and training", "",
          f"Final dataset seed: `{manifest['seed']}`. " + ", ".join(f"{key}: {value['count']:,}" for key, value in manifest["splits"].items()) + ".",
          "The network receives two camera channels plus eight physical calibration values. It predicts twenty non-piston Noll coefficients in radians and charge 0–6. Generating phase, charge, and requested phase amplitude are not network inputs. The field basis remains Gaussian amplitude with a smooth Zernike phase plus a centered ideal vortex; this is not unrestricted phase-map recovery.", "",
          f"The pilot search selected `{search['winner']['architecture']}` using only validation mean circular phase RMSE. Final training completed {final['epochs_completed']} epochs; checkpoint selection used epoch {final['best_epoch']}. Training time was {final['training_seconds']:.2f} s on {final['training']['environment']['device_name']}. Dataset generation, search and evaluation are additional costs.", "",
          _table(["Pilot architecture", "Validation mean RMSE (rad)", "Parameters", "Conv/Linear MFLOPs", "Training time (s)"],
                 [[t["architecture"], _num(t["best_validation_circular_rmse_rad"]), f"{t['complexity']['parameters']:,}",
                   f"{t['complexity']['flops']/1e6:.3f}", f"{t['training_seconds']:.2f}"] for t in search["trials"]]), "",
          "Pilot scores use a separate smaller dataset and must not be compared directly to final held-out scores. Test and OOD evaluation were not used to tune the model after these results were inspected.", "",
          "![Learning curves](learning_curves.png)", "", "## Hardware-input ablation", ""]
    if ablation:
        lower = [SPLIT_LABELS[s].lower() for s in SPLITS
                 if evaluation["splits"][s]["mean_circular_rmse_rad"] < ablation["splits"][s]["mean_circular_rmse_rad"]]
        higher = [SPLIT_LABELS[s].lower() for s in SPLITS
                  if evaluation["splits"][s]["mean_circular_rmse_rad"] > ablation["splits"][s]["mean_circular_rmse_rad"]]
        ablation_interpretation = ("Results are mixed. " if lower and higher else "")
        if lower:
            ablation_interpretation += "Conditioning lowers mean phase RMSE for " + "; ".join(lower) + ". "
        if higher:
            ablation_interpretation += "It raises mean phase RMSE for " + "; ".join(higher) + ". "
        ablation_interpretation += "This single run does not establish a universal gain from hardware conditioning."
        md += [_table(["Evaluation set", "Conditioned RMSE (rad)", "No-hardware RMSE (rad)", "Conditioned charge", "No-hardware charge"],
                      [[SPLIT_LABELS[s], _num(evaluation["splits"][s]["mean_circular_rmse_rad"]), _num(ablation["splits"][s]["mean_circular_rmse_rad"]),
                        f"{100*evaluation['splits'][s]['charge_accuracy']:.2f}%", f"{100*ablation['splits'][s]['charge_accuracy']:.2f}%"] for s in SPLITS]), "",
               ablation_interpretation, "",
               "Both runs use the same architecture family and data splits; the ablation removes hardware inputs from both FiLM and the output head. This is one training run per condition, not a multi-seed significance test.", "",
               "![Hardware-input ablation](hardware_ablation.png)", ""]
        if ablation_training:
            md += [f"Ablation training completed {ablation_training['epochs_completed']} epochs in {ablation_training['training_seconds']:.2f} s; validation selected epoch {ablation_training['best_epoch']}.", ""]
    else:
        md += ["Pending. No ablation improvement is claimed before its evaluation completes.", ""]
    md += ["## Sampling and photon-noise checks", ""]
    if robustness:
        md += [_table(["Condition", "Cases", "Mean RMSE (rad)", "95th percentile (rad)", "Charge accuracy"],
                      [[name, value["samples"], _num(value["mean_circular_rmse_rad"]), _num(value["p95_circular_rmse_rad"]),
                        f"{100*value['charge_accuracy']:.2f}%"] for name, value in robustness["conditions"].items()]), "",
               "These are the same fixed 35 held-out cases, stratified by charge, not 35 independent cases per condition. Pupil refinement changes 80 to 120 samples while scoring on the 80-sample pupil; camera windows and spectral quadrature remain fixed. Poisson noise uses total expected photon counts, without read noise or detector calibration errors. This does not establish full convergence or experimental robustness.", "",
               "![Sampling and photon-noise checks](robustness.png)", ""]
    else:
        md += ["Pending; no robustness numbers are inferred.", ""]
    md += ["## Matched comparison with conventional implementations", ""]
    partial_cost_rows = [["CNN Conv2d/Linear", f"{c['flops']/1e6:.3f}", "Fixed per image", c["excluded"]]]
    if benchmark:
        md += [f"Measured {len(benchmark['cases'])}/{benchmark['expected_cases']} deterministically selected cases. This is a small matched subset, separate from the large evaluation above. "
               "The same regenerated CPU float64 raw camera is supplied to every inverse; training/evaluation storage used float32-generated images. "
               "All methods use the same per-case intersection support and a fixed central exclusion; full individual-support metrics remain in the JSON.", ""]
        rows = [r for r in benchmark["summary"] if r["split"] == "all"]
        md += [_table(["Method", "Cases", "Common RMSE (rad)", "Coverage", "Charge accuracy", "Latency p50 / p95 (ms)", "Errors"],
                      [[METHOD_LABELS.get(r["method"], r["method"]), r["cases"], _num(r["common_pupil_circular_rmse_mean_rad"]),
                        f"{r['common_pupil_coverage_mean_pct']:.1f}%", f"{r['charge_accuracy_pct_all_cases']:.2f}%",
                        _num(r["latency_p50_ms"], 3) + " / " + _num(r["latency_p95_ms"], 3), r["failed_cases"]] for r in rows]), "",
               benchmark["latency_scope"], "",
               f"Benchmark environment: {benchmark['platform']}; processor `{benchmark.get('cpu_model', benchmark['processor'])}`; PyTorch CPU threads {benchmark['torch_cpu_threads']}; GPU `{benchmark['cuda_device']}`. Device rows have different hardware and must not be read as an algorithm-only speedup. Original environment fields remain in [matched_benchmark.json](matched_benchmark.json).", "",
               "Geometric charge is the continuous circulation estimate, rounded only for the integer column; it is not calculated from the global-LMSE phase. Out-of-range estimates are not clipped and unavailable predictions count against charge accuracy. The two geometric rows share gradients and one diagnostic run; their timings must not be added. Disconnected-support and convergence flags remain in the JSON.", "",
               "On this matched subset, the coherent fit has lower phase error and the CNN has shorter measured latency. The coherent inverse fits the same optical model used to synthesize the camera, so its tiny residual measures in-model self-consistency, not experimental accuracy or uniqueness.", "",
               "![Matched subset](matched_benchmark.png)", ""]
        calibration = [case["methods"]["coherent_nonlinear_cpu"]["offline_template_calibration_ms"]
                       for case in benchmark["cases"] if "offline_template_calibration_ms" in case["methods"].get("coherent_nonlinear_cpu", {})]
        if calibration:
            md += [f"Coherent calibration outside the reconstruction timer generates seven zero-Zernike charge templates per geometry: median {np.median(calibration):.3f} ms, range {min(calibration):.3f}–{max(calibration):.3f} ms over {len(calibration)} cases. OpticalModel setup and raw-camera generation are also excluded from reconstruction timings. The geometric benchmark uses no flat-reference subtraction.", ""]
        failures = []
        for case in benchmark["cases"]:
            prediction = case["methods"].get("cnn_cpu", case["methods"].get("cnn_cuda", {}))
            if prediction.get("recovered_charge") != case["input_charge"]:
                failures.append([case["case_id"], case["hardware_id"], case["input_charge"],
                                 prediction.get("recovered_charge", "NR"),
                                 _num(prediction.get("common_pupil_circular_rmse_rad")),
                                 _num(prediction.get("metadata", {}).get("cnn_charge_confidence"), 6)])
        if failures:
            md += ["CNN charge failures on this matched subset (CPU prediction when available):", "",
                   _table(["Case ID", "Hardware", "True charge", "Predicted charge", "Common RMSE (rad)", "Softmax confidence"], failures), "",
                   "Softmax confidence is not calibrated correctness; confidently wrong predictions are retained. The phase figures below use the first predeclared charge-4 case in each split, independent of error.", ""]
        for split in ("test", "ood_interpolation"):
            name = f"phase_example_{split}.png"
            if name in assets:
                md += [f"![Matched phase example, {SPLIT_LABELS[split]}]({name})", ""]
        costs = []
        for method in ("geometric_branchcut_cpu", "coherent_nonlinear_cpu"):
            values = [case["methods"][method].get("cost") for case in benchmark["cases"] if method in case["methods"]]
            values = [v for v in values if v]
            key = "estimated_dominant_spmv_flops" if method.startswith("geometric") else "estimated_dominant_propagation_flops"
            if values:
                counts = [v[key] for v in values]
                label = "Geometric global + cut sparse matvecs" if method.startswith("geometric") else "Coherent fit propagation"
                costs.append([label, f"{np.median(counts)/1e6:.3f}", f"{min(counts)/1e6:.3f}–{max(counts)/1e6:.3f}", values[0]["excluded"]])
        if costs:
            partial_cost_rows.extend(costs)
            md += [_table(["Partial operation estimate", "Median MFLOPs", "Range MFLOPs", "Excluded work"], partial_cost_rows), ""]
    else:
        md += ["Pending. No latency or conventional-method speedup is guessed.", ""]
    md += ["## Computational cost and literature context", "",
           f"The CNN has **{c['parameters']:,} parameters**, **{c['macs']:,} Conv2d/Linear MACs**, and **{c['flops']:,} dominant real FLOPs** per batch-1 2×128×128 input, using two FLOPs per MAC. Excluded: {c['excluded']}. This is an analytical layer count, not total application FLOPs or a hardware-counter measurement.", "",
           "For the local geometric implementation, the recorded partial count is `4 × (2E + components) × LSQR iterations`, summed over both integrations. Coherent fitting counts actual scalar/derivative forward calls and estimates complex matrix products, FFTs, and pointwise propagation; optimizer/SVD, initialization, normalization and other operations are excluded. Total FLOPs for these numerical inverses are NR. Partial counts with different omissions are not exact total-cost ratios.", "",
           _table(["Published experiment", "Reported accuracy", "Reported timing", "FLOPs"], [
               ["[Wu et al. 2015](https://arxiv.org/pdf/1504.02503), Table 4 / PDF pp. 7, 9", "Seven DM modes: correlation 0.842–0.993; RMS 0.20–0.62 λ", "3.1 ms CPU algorithm; ≈13 ms control loop", "NR"],
               ["[Wu et al. 2016](https://doi.org/10.1364/OL.41.003169), Figs. 6–8", "Charge-4 plate: four jumps 2.10π, 2.01π, 2.18π, 2.05π; expected 2π", "NR", "NR"]]), "",
           "NR means not reported. Historical experimental metrics and hardware differ from this synthetic benchmark: correlation, phase-jump accuracy and circular RMSE are distinct quantities. The paper-inspired pixel-to-gradient/branch-cut diagnostic is not an exact reproduction of the vortex experiment. The nonlinear coherent fit is a separate inverse method. Neither local result is evidence that the published experiment was outperformed.", "",
           "## Evidence and reproduction", "",
           f"Dataset manifest SHA-256: `{manifest_hash}`. Dataset-content identifier: `{manifest['dataset_sha256']}`. Evaluated checkpoint SHA-256: `{evaluation['checkpoint_sha256']}`.", "",
           "Run after training/evaluation and optional benchmark artifacts exist:", "",
           "```sh", "python -m plenoptic_studio.cnn.report --runs ../cnn-runs --dataset ../cnn-data/full-20261118 --output docs/cnn_validation", "```", "",
           "The script performs no inference and regenerates all numbers from saved evidence. It rejects mismatched dataset/checkpoint hashes, removes local absolute paths, separates large per-case rows into compressed CSV files, and marks missing runs as pending. [report_index.json](report_index.json) lists original source hashes and generated artifacts; [dataset_manifest.json](dataset_manifest.json), [evaluation_summary.json](evaluation_summary.json), and [final_training.json](final_training.json) preserve configuration and measured summaries.", ""]
    (output / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    block = ["## Measured results", "", metrics_table, "", domain_note, "", " ".join(worst), "",
             f"Selected residual CNN: {c['parameters']:,} parameters; {c['flops']/1e6:.3f} million Conv/Linear FLOPs per image (2 FLOPs/MAC; preprocessing, normalization, activation and phase synthesis excluded). "
             "Measured latency, conventional-method comparisons, ablation, uncertainty and provenance are documented in [the reproducible results report](RESULTS.md).", "",
             "![Hardware generalization](hardware_generalization.png)", ""]
    if benchmark:
        rows = [r for r in benchmark["summary"] if r["split"] == "all"]
        block += [f"Matched small comparison: {len(benchmark['cases'])}/{benchmark['expected_cases']} cases, on {benchmark.get('cpu_model', benchmark['processor'])} and {benchmark['cuda_device']}.", "",
                  _table(["Method", "Common-pupil RMSE (rad)", "Charge accuracy", "Median / p95 latency (ms)"],
                         [[METHOD_LABELS.get(r["method"], r["method"]), _num(r["common_pupil_circular_rmse_mean_rad"]),
                           f"{r['charge_accuracy_pct_all_cases']:.2f}%", _num(r["latency_p50_ms"], 3) + " / " + _num(r["latency_p95_ms"], 3)] for r in rows]), "",
                  "CNN times include preprocessing and phase synthesis after warmup. Coherent model calibration is outside the timer. Both geometric rows share one full diagnostic run (global plus branch-cut solves), so those times are not independent solve times. Their charge comes from measured-gradient circulation, not either reconstructed phase. All methods use the same common support; coverage and partial operation-count exclusions are in the report. Published-paper timing and accuracy use different hardware/metrics and are listed separately.", ""]
        block += [_table(["Partial operation estimate", "Median MFLOPs", "Range MFLOPs", "Excluded work"], partial_cost_rows), "",
                  "These are partial analytical operation counts with different omissions, not exact total FLOPs or hardware counters. The coherent fit is more accurate on this matched synthetic subset; the CNN gives lower inference latency. No experimental superiority is claimed.", ""]
    if ablation:
        block += [ablation_interpretation + " Only one training seed was tested per condition.", ""]
    if pending:
        block.insert(2, "Some evidence is pending: " + ", ".join(pending) + ".\n")
    (output / "measured_results.md").write_text("\n".join(block), encoding="utf-8")
    index = {"schema_version": 1, "generated_utc": datetime.now(timezone.utc).isoformat(),
             "complete": not pending, "pending": pending, "sources": sources,
             "report_environment": report_environment,
             "plots": assets, "dataset_manifest_sha256": manifest_hash,
             "checkpoint_sha256": evaluation["checkpoint_sha256"]}
    _dump(output / "report_index.json", index)
    print(json.dumps({"complete": not pending, "pending": pending, "plots": assets, "output": str(output)}, indent=2))
    return index


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("docs/cnn_validation"))
    generate_report(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
