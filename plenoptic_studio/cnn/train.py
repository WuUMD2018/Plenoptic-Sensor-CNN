"""Reproducible pilot architecture search, larger-data training, and held-out evaluation.

Examples (run from the repository root):
  python -m plenoptic_studio.cnn.train search --dataset datasets/pilot --output runs/search
  python -m plenoptic_studio.cnn.train fit --dataset datasets/full --output runs/final --search runs/search/search.json
  python -m plenoptic_studio.cnn.train evaluate --dataset datasets/full --checkpoint runs/final/best.pt --output runs/evaluation
Test and hardware-holdout splits are never opened during architecture selection
or fitting. Checkpoints are selected using validation circular phase RMSE only.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .forward import HARDWARE_FIELDS
from .model import ARCHITECTURES, PlenopticCNN, complexity, load_checkpoint
from ..optics import _pupil_grid, _azimuth


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def environment(device):
    return {"python": platform.python_version(), "platform": platform.platform(),
            "torch": str(torch.__version__), "numpy": np.__version__, "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if str(device).startswith("cuda") else platform.processor(),
            "torch_threads": torch.get_num_threads(), "cuda": torch.version.cuda,
            "float32_matmul_precision": torch.get_float32_matmul_precision()}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_manifest(dataset):
    manifest = json.loads((Path(dataset) / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("status") != "complete":
        raise ValueError("Only a complete schema-1 dataset can be used for training or evaluation.")
    if tuple(manifest.get("hardware_fields", ())) != HARDWARE_FIELDS:
        raise ValueError("Dataset hardware field order is incompatible.")
    if manifest.get("coefficient_noll_indices") != list(range(2, 22)):
        raise ValueError("Dataset must label Noll j2..21 in radians.")
    if manifest.get("sampling", {}).get("image_size") != 128 or manifest.get("charge_classes") != list(range(7)):
        raise ValueError("Dataset must use 128-pixel CNN inputs and charges 0..6.")
    return manifest


class ArraySplit:
    """Memory-map source arrays; optionally keep a split on GPU for training speed."""
    def __init__(self, directory, device="cpu", preload=False):
        self.directory = Path(directory)
        self.arrays = {key: np.load(self.directory / f"{key}.npy", mmap_mode="r", allow_pickle=False)
                       for key in ("images", "hardware", "coefficients", "charges", "hardware_id", "sample_id")}
        self.count = len(self.arrays["charges"])
        if self.count == 0 or any(len(a) != self.count for a in self.arrays.values()):
            raise ValueError(f"Invalid or empty dataset split: {directory}")
        self.device = torch.device(device)
        self.tensors = {}
        if preload:
            for key in ("images", "hardware", "coefficients", "charges"):
                self.tensors[key] = torch.from_numpy(np.array(self.arrays[key])).to(self.device)

    def batch(self, indices):
        keys = ("images", "hardware", "coefficients", "charges")
        if self.tensors:
            ids = indices if isinstance(indices, slice) else torch.as_tensor(indices, device=self.device, dtype=torch.long)
            values = [self.tensors[key][ids] for key in keys]
        else:
            values = [torch.from_numpy(np.array(self.arrays[key][indices])).to(self.device) for key in keys]
        return values[0].float(), values[1].float(), values[2].float(), values[3].long()


def phase_metric_tensors(device):
    axis, mask, _, basis = _pupil_grid(8., 10., 80)
    theta, _ = _azimuth(axis)
    return (torch.tensor(basis[1:, mask], dtype=torch.float64, device=device),
            torch.tensor(theta[mask], dtype=torch.float64, device=device))


@torch.inference_mode()
def evaluate(model, split, batch_size=256, include_rows=False):
    """Physical circular phase error on the common unvignetted 80x80 pupil.

    The supplied dataset generator enforces beam_diameter <= objective_diameter.
    Thus its dimensionless pupil basis/mask are identical for all hardware rows.
    Reject clipped datasets rather than applying an incorrect shared metric mask.
    """
    if np.any(split.arrays["hardware"][:, 4] > split.arrays["hardware"][:, 0]):
        raise ValueError("This vectorized evaluation requires unvignetted generated pupils.")
    model.eval()
    basis, theta = phase_metric_tensors(split.device)
    coefficient_errors, phase_errors, predicted, confidences = [], [], [], []
    truth = np.asarray(split.arrays["charges"])
    for start in range(0, split.count, batch_size):
        images, hardware, coeff, charge = split.batch(slice(start, min(start + batch_size, split.count)))
        output = model(images, hardware)
        probabilities = output["charge_logits"].softmax(1)
        confidence, q = probabilities.max(1)
        difference = output["coefficients"] - coeff
        phase = difference.double() @ basis + (q - charge)[:, None] * theta
        sine, cosine = torch.sin(phase).mean(1), torch.cos(phase).mean(1)
        offset = torch.where(torch.hypot(sine, cosine) > 1e-12,
                             torch.atan2(sine, cosine), torch.zeros_like(sine))
        residual = torch.atan2(torch.sin(phase - offset[:, None]), torch.cos(phase - offset[:, None]))
        coefficient_errors.extend(difference.square().mean(1).sqrt().cpu().tolist())
        phase_errors.extend(residual.square().mean(1).sqrt().cpu().tolist())
        predicted.extend(q.cpu().tolist())
        confidences.extend(confidence.cpu().tolist())
    errors, qhat, confidence = np.asarray(phase_errors), np.asarray(predicted), np.asarray(confidences)
    correct = qhat == truth
    confusion = np.zeros((7, 7), dtype=np.int64)
    np.add.at(confusion, (truth, qhat), 1)
    ece = 0.
    for low in np.arange(0., 1., .1):
        selected = (confidence >= low) & (confidence <= 1 if low > .85 else confidence < low + .1)
        if selected.any():
            ece += selected.mean() * abs(correct[selected].mean() - confidence[selected].mean())
    metrics = {"samples": split.count, "charge_accuracy": float(correct.mean()),
               "mean_circular_rmse_rad": float(errors.mean()), "median_circular_rmse_rad": float(np.median(errors)),
               "p95_circular_rmse_rad": float(np.percentile(errors, 95)),
               "mean_circular_score_percent": float(100 * np.maximum(0, 1 - errors / np.pi).mean()),
               "mean_coefficient_rmse_rad": float(np.mean(coefficient_errors)),
               "charge_expected_calibration_error_10bins": float(ece), "charge_confusion_matrix": confusion.tolist(),
               "phase_metric": "Circular residual on the full unvignetted 80x80 pupil, after one global phase-offset alignment; includes charge mistakes.",
               "by_charge": {str(q): {"count": int((truth == q).sum()),
                                      "accuracy": float(correct[truth == q].mean()),
                                      "mean_circular_rmse_rad": float(errors[truth == q].mean())}
                             for q in range(7) if np.any(truth == q)},
               "by_hardware": {str(int(h)): {"count": int((split.arrays["hardware_id"] == h).sum()),
                                             "accuracy": float(correct[split.arrays["hardware_id"] == h].mean()),
                                             "mean_circular_rmse_rad": float(errors[split.arrays["hardware_id"] == h].mean())}
                               for h in np.unique(split.arrays["hardware_id"])}}
    if include_rows:
        metrics["rows"] = [{"sample_id": int(split.arrays["sample_id"][i]), "hardware_id": int(split.arrays["hardware_id"][i]),
                            "true_charge": int(truth[i]), "predicted_charge": int(qhat[i]),
                            "confidence": float(confidence[i]), "circular_rmse_rad": float(errors[i]),
                            "coefficient_rmse_rad": float(coefficient_errors[i])} for i in range(split.count)]
    return metrics


def fit(dataset, output, architecture="compact", conditioning=True, epochs=80, batch_size=128,
        learning_rate=1e-3, seed=42, device="cpu", patience=20, preload=False):
    dataset, output = Path(dataset), Path(output)
    read_manifest(dataset)
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    train = ArraySplit(dataset / "train", device, preload)
    val = ArraySplit(dataset / "val", device, preload)
    scales = np.maximum(np.std(train.arrays["coefficients"], axis=0), .03).astype(np.float32)
    model = PlenopticCNN({"architecture": architecture, "conditioning": conditioning,
                         "coeff_scales": scales.tolist()}).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=learning_rate * .02)
    hw = np.asarray(train.arrays["hardware"])
    manifest_bytes = (dataset / "manifest.json").read_bytes()
    metadata = {"dataset_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "hardware_fields": list(HARDWARE_FIELDS),
                "hardware_bounds": np.stack((hw.min(0), hw.max(0)), axis=1).astype(float).tolist(),
                "hardware_designs": np.unique(hw, axis=0).astype(float).tolist(),
                "training_samples": train.count, "validation_samples": val.count,
                "seed": seed, "epochs_requested": epochs, "batch_size": batch_size,
                "learning_rate": learning_rate, "conditioning": conditioning,
                "selection_metric": "validation mean circular phase RMSE including charge mistakes",
                "preprocessing": "area resize 128x128 then channels sqrt(I/meanI), log1p(I/meanI)",
                "charge_range": [0, 6], "smooth_phase_ptp_range_rad": [0., 8.],
                "basis": "Noll j2..21 plus centered ideal achromatic integer vortex; piston fixed to zero",
                "environment": environment(device)}
    history, best, best_epoch, started = [], float("inf"), 0, time.perf_counter()
    generator = np.random.default_rng(seed)
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.
        order = generator.permutation(train.count)
        epoch_start = time.perf_counter()
        for start in range(0, train.count, batch_size):
            ids = order[start:start + batch_size]
            image, hardware, coeff, charge = train.batch(ids)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(image, hardware)
            modal_loss = ((prediction["coefficients"] - coeff) / model.coeff_scale).square().mean()
            charge_loss = F.cross_entropy(prediction["charge_logits"], charge)
            loss = modal_loss + .5 * charge_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss; no checkpoint will be promoted.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            running_loss += loss.item() * len(ids)
        scheduler.step()
        validation = evaluate(model, val, batch_size)
        score = validation["mean_circular_rmse_rad"]
        row = {"epoch": epoch, "train_loss": running_loss / train.count,
               "validation_circular_rmse_rad": score, "validation_charge_accuracy": validation["charge_accuracy"],
               "seconds": time.perf_counter() - epoch_start}
        history.append(row)
        if score < best:
            best, best_epoch = score, epoch
            payload = {"schema_version": 1, "config": model.config,
                       "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                       "training": {**metadata, "best_epoch": epoch, "training_seconds_to_checkpoint": time.perf_counter() - started},
                       "metrics": {"validation": validation}}
            torch.save(payload, output / "best.pt")
        write_json(output / "history.json", history)
        print(json.dumps({"architecture": architecture, "conditioning": conditioning, **row}), flush=True)
        if patience and epoch - best_epoch >= patience:
            break
    result = {"architecture": architecture, "conditioning": conditioning, "best_epoch": best_epoch,
              "epochs_completed": len(history), "best_validation_circular_rmse_rad": best,
              "training_seconds": time.perf_counter() - started, "checkpoint": str((output / "best.pt").resolve()),
              "complexity": complexity(model), "training": metadata}
    write_json(output / "training_summary.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("search", "fit", "evaluate"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--preload", action="store_true", help="Keep images on the chosen device; needs ~2GiB for 28k float16 training samples.")
    parser.add_argument("--architecture", choices=tuple(ARCHITECTURES), default="compact")
    parser.add_argument("--architectures", nargs="+", choices=tuple(ARCHITECTURES), default=list(ARCHITECTURES))
    parser.add_argument("--search", type=Path, help="Read the frozen winning architecture from a completed pilot search.")
    parser.add_argument("--no-conditioning", action="store_true", help="Hardware ablation: remove every hardware path.")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args(argv)
    if args.batch_size <= 0 or args.threads <= 0 or (args.epochs is not None and args.epochs <= 0):
        parser.error("Epochs, batch size and CPU threads must be positive.")
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "evaluate":
        if not args.checkpoint:
            parser.error("evaluate requires --checkpoint")
        read_manifest(args.dataset)
        model, checkpoint = load_checkpoint(args.checkpoint, args.device)
        report = {"checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  "dataset_manifest_sha256": hashlib.sha256((args.dataset / "manifest.json").read_bytes()).hexdigest(),
                  "environment": environment(args.device), "architecture": model.config,
                  "complexity": complexity(model), "splits": {}}
        for name in ("test", "ood_interpolation", "ood_extrapolation"):
            if (args.dataset / name / "images.npy").is_file():
                split = ArraySplit(args.dataset / name, args.device, args.preload)
                report["splits"][name] = evaluate(model, split, args.batch_size, include_rows=True)
                print(name, {k: v for k, v in report["splits"][name].items() if k not in ("rows", "by_hardware", "by_charge", "charge_confusion_matrix")}, flush=True)
        write_json(args.output / "evaluation.json", report)
        return
    architecture = args.architecture
    if args.search:
        architecture = json.loads(args.search.read_text(encoding="utf-8"))["winner"]["architecture"]
    kwargs = dict(dataset=args.dataset, epochs=args.epochs or (30 if args.command == "search" else 80),
                  batch_size=args.batch_size, learning_rate=args.learning_rate, seed=args.seed,
                  device=args.device, patience=args.patience, preload=args.preload)
    if args.command == "search":
        trials = []
        for architecture in args.architectures:
            trials.append(fit(output=args.output / architecture, architecture=architecture, conditioning=True, **kwargs))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        winner = min(trials, key=lambda row: row["best_validation_circular_rmse_rad"])
        write_json(args.output / "search.json", {"selection": "minimum validation mean circular phase RMSE; no test or OOD data accessed",
                                                "trials": trials, "winner": winner})
        print("Frozen architecture:", winner["architecture"], flush=True)
    else:
        fit(output=args.output, architecture=architecture, conditioning=not args.no_conditioning, **kwargs)


if __name__ == "__main__":
    main()
