"""Reproduce the four-case raw-camera precision check in forward_parity.json.

From the repository root:
  python docs/cnn_validation/reproduce_forward_parity.py --device all --output parity-rerun.json
CPU-only mode does not run any CUDA calculations. This script never changes the
recorded evidence unless the caller explicitly chooses that output path.
"""
from pathlib import Path
import argparse
from dataclasses import asdict
import hashlib
import json
import platform
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import scipy
import torch

from plenoptic_studio.optics import Parameters, OpticalModel
from plenoptic_studio.cnn.forward import TorchOpticalModel


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "all"), default="all")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    devices = ["cpu"] if args.device == "cpu" else (["cuda"] if args.device == "cuda" else ["cpu", "cuda"])
    if "cuda" in devices and not torch.cuda.is_available():
        if args.device == "cuda":
            parser.error("CUDA was requested but is unavailable.")
        devices.remove("cuda")
    parameters = Parameters()
    reference = OpticalModel(parameters, pupil_resolution=80, camera_min=192)
    coefficients = np.random.default_rng(20261117).normal(0, .15, (100, 20)).astype(np.float32)[:4]
    charges = np.arange(4)
    expected = np.stack([reference.forward(c, vortex_charge=int(q)) for c, q in zip(coefficients, charges)])
    results = []
    with torch.inference_mode():
        for device in devices:
            for precision in ("float64", "float32"):
                actual = TorchOpticalModel(reference, device=device, precision=precision)(coefficients, charges).cpu().numpy()
                results.append({"device": device, "precision": precision,
                                "relative_l2_error": float(np.linalg.norm(actual-expected)/np.linalg.norm(expected)),
                                "maximum_absolute_error": float(np.max(np.abs(actual-expected)))})
    report = {"parameters": asdict(parameters), "seed": 20261117, "cases": 4,
              "charges": charges.tolist(), "coefficients_rad": coefficients.tolist(),
              "pupil_resolution": 80, "camera_shape": [reference.n, reference.n],
              "environment": {"python": platform.python_version(), "numpy": np.__version__,
                              "scipy": scipy.__version__, "torch": str(torch.__version__),
                              "float32_matmul_precision": torch.get_float32_matmul_precision(),
                              "cuda_device": torch.cuda.get_device_name(0) if "cuda" in devices else None},
              "source_sha256": {name: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
                                for name, path in (("optics.py", "plenoptic_studio/optics.py"),
                                                   ("forward.py", "plenoptic_studio/cnn/forward.py"))},
              "results": results}
    serialized = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
