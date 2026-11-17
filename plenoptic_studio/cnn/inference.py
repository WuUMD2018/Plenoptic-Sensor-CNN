"""Image-only CNN inference and adapters for the synthetic GUI laboratory.

Only camera intensity and eight physical calibration values enter the network.
Generating phase, charge, and Zernike weights are used after inference for scoring.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
import hashlib
import time

import numpy as np

from ..optics import (MODES, Parameters, OpticalModel, SimulationResult,
                      SIMILARITY_DEFINITION, WRAPPED_SIMILARITY_DEFINITION,
                      _azimuth, _check_cancel, _pupil_grid, compare_wavefronts,
                      make_wavefront, phase_winding_number, validate_parameters)

DEFAULT_CHECKPOINT = Path(__file__).parent / "checkpoints" / "default.pt"
PREPROCESS_DESCRIPTION = "Area resize to 128x128, divide by resized mean intensity, sqrt and log1p channels."


@dataclass
class Prediction:
    phase: np.ndarray
    coefficients: np.ndarray  # Noll j2..21, radians; piston is absent.
    vortex_charge: int
    mask: np.ndarray
    metadata: dict


class CNNPredictor:
    def __init__(self, model, payload, checkpoint, device="cpu"):
        from .forward import HARDWARE_FIELDS
        self.model, self.payload = model, payload
        self.checkpoint = str(Path(checkpoint).resolve())
        self.checkpoint_sha256 = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
        self.device = str(device)
        training = payload.get("training", {})
        if tuple(training.get("hardware_fields", ())) != HARDWARE_FIELDS:
            raise ValueError("Checkpoint hardware field order is missing or incompatible.")
        self.hardware_bounds = np.asarray(training.get("hardware_bounds"), dtype=float)
        if (self.hardware_bounds.shape != (8, 2) or
                not np.all(np.isfinite(self.hardware_bounds)) or
                np.any(self.hardware_bounds[:, 0] > self.hardware_bounds[:, 1])):
            raise ValueError("Checkpoint requires eight finite hardware training bounds.")
        self.hardware_designs = None
        try:
            designs = np.asarray(training.get("hardware_designs"), dtype=float)
            if designs.ndim == 2 and designs.shape[1] == 8 and len(designs) and np.all(np.isfinite(designs)):
                self.hardware_designs = designs
        except (TypeError, ValueError):
            pass  # Older checkpoints may provide bounds without sampled designs.
        self.model.eval()

    def hardware_seen_in_training(self, parameters):
        from .forward import parameters_to_hardware
        if self.hardware_designs is None:
            return None
        hardware = parameters_to_hardware(parameters)
        return bool(np.any(np.all(np.isclose(self.hardware_designs, hardware[None], rtol=1e-5, atol=1e-7), axis=1)))

    def domain_warnings(self, parameters):
        from .forward import HARDWARE_FIELDS, parameters_to_hardware
        hardware = parameters_to_hardware(parameters)
        warnings = []
        for field, value, (lower, upper) in zip(HARDWARE_FIELDS, hardware, self.hardware_bounds):
            tolerance = max(abs(lower), abs(upper), 1.0) * 1e-6
            if value < lower - tolerance or value > upper + tolerance:
                warnings.append(f"CNN outside training range: {field}={float(value):g}; trained {lower:g}–{upper:g}.")
        if self.hardware_seen_in_training(parameters) is False:
            warnings.append("Hardware combination was not included in training; in-range values do not guarantee accuracy.")
        if parameters.beam_diameter_mm > parameters.objective_diameter_mm:
            warnings.append("CNN beam support is clipped by the objective; inspect the training domain and reconstruction.")
        return warnings

    def predict_image(self, image, parameters: Parameters, *, pupil_resolution=80, cancel=None):
        """Predict without reading phase_ptp_rad, vortex_charge or generating weights.

        Network latency includes only the model forward pass. Image conversion,
        normalization, output decoding, and phase synthesis are timed separately.
        """
        import torch
        from .forward import HARDWARE_FIELDS, parameters_to_hardware, preprocess_images
        _check_cancel(cancel)
        # Sanitize the generation-only fields before validation or pupil synthesis.
        physical = replace(parameters, phase_ptp_rad=0.0, vortex_charge=0)
        validate_parameters(physical)
        image = np.asarray(image)
        if image.ndim != 2 or not np.all(np.isfinite(image)) or np.any(image < 0) or image.sum() <= 0:
            raise ValueError("CNN requires a finite, nonnegative 2D camera image with positive energy.")
        before = time.perf_counter()
        raw_hardware = parameters_to_hardware(physical)
        camera = torch.as_tensor(np.ascontiguousarray(image), dtype=torch.float32, device=self.device)
        inputs = preprocess_images(camera, size=128)
        hardware = torch.as_tensor(raw_hardware[None], dtype=torch.float32, device=self.device)
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize(self.device)
        preprocessing_ms = (time.perf_counter() - before) * 1000
        _check_cancel(cancel)
        with torch.inference_mode():
            before = time.perf_counter()
            output = self.model(inputs, hardware)
            if str(self.device).startswith("cuda"):
                torch.cuda.synchronize(self.device)
            latency_ms = (time.perf_counter() - before) * 1000
        _check_cancel(cancel)
        coefficients = output["coefficients"].detach().cpu().numpy()
        logits = output["charge_logits"].detach().cpu()
        if coefficients.shape != (1, 20) or tuple(logits.shape) != (1, 7):
            raise ValueError("CNN output must contain twenty modal coefficients and seven charge logits.")
        if not np.all(np.isfinite(coefficients)) or not bool(torch.isfinite(logits).all()):
            raise ValueError("CNN produced nonfinite predictions.")
        probabilities = torch.softmax(logits, dim=1).numpy()[0]
        charge = int(np.argmax(probabilities))
        coefficients = coefficients[0].astype(float)
        axis, mask, _, basis = _pupil_grid(physical.beam_diameter_mm,
                                         physical.objective_diameter_mm, pupil_resolution)
        mask = mask.copy()
        phase = np.einsum("k,kij->ij", coefficients, basis[1:])
        theta, center = _azimuth(axis)
        phase += charge * theta
        if charge:
            mask[center] = False
        phase[mask] -= phase[mask].mean()
        phase[~mask] = 0
        metadata = {
            "reconstruction_method": "cnn", "recovered_vortex_charge": charge,
            "cnn_charge_confidence": float(probabilities[charge]),
            "cnn_charge_probabilities": probabilities.tolist(),
            "cnn_confidence_definition": "Softmax probability; not a calibrated accuracy guarantee.",
            "inference_latency_ms": latency_ms, "preprocessing_latency_ms": preprocessing_ms,
            "inference_latency_scope": "One model forward pass only; excludes optical generation, preprocessing, phase synthesis and scoring.",
            "cnn_checkpoint": self.checkpoint, "cnn_schema_version": self.payload["schema_version"],
            "cnn_checkpoint_sha256": self.checkpoint_sha256,
            "cnn_architecture": self.payload["config"]["architecture"], "cnn_device": self.device,
            "cnn_training_manifest_hash": self.payload.get("training", {}).get("dataset_manifest_sha256", self.payload.get("training", {}).get("manifest_hash")),
            "cnn_training_scope": "Synthetic scalar-optics training; performance on experimental camera data requires independent validation.",
            "cnn_hardware_fields": list(HARDWARE_FIELDS), "cnn_hardware_inputs": raw_hardware.tolist(),
            "cnn_training_hardware_bounds": self.hardware_bounds.tolist(),
            "cnn_hardware_seen_in_training": self.hardware_seen_in_training(physical),
            "cnn_domain_warnings": self.domain_warnings(physical),
            "cnn_preprocessing": PREPROCESS_DESCRIPTION,
            "cnn_phase_basis": "Noll j2..21 in radians plus predicted integer charge 0..6 times atan2(y,x); piston removed.",
        }
        return Prediction(phase, coefficients, charge, mask, metadata)

    predict = predict_image


def load_model(checkpoint=DEFAULT_CHECKPOINT, device="cpu"):
    """Load a safe tensor/primitive checkpoint, with no conventional fallback."""
    from .model import load_checkpoint
    model, payload = load_checkpoint(checkpoint, device=device)
    return CNNPredictor(model, payload, checkpoint, device)


def predict_image(image, parameters, predictor, **kwargs):
    return predictor.predict_image(image, parameters, **kwargs)


def simulate_cnn(p, weights, predictor, progress=None, cancel=None, *, model=None):
    """Generate a camera frame, infer from that frame, then compare to truth."""
    start = time.perf_counter()
    _check_cancel(cancel)
    model = model or OpticalModel(p)
    if model.p != p:
        raise ValueError("Optical model parameters differ from simulation parameters.")
    wf = make_wavefront(p, weights, model.pupil_resolution)
    if progress:
        progress("Propagating the input through the plenoptic sensor…")
    image = model.forward(wf.coefficients, cancel=cancel)
    if progress:
        progress("Running the trained CNN on camera intensity and physical calibration…")
    prediction = predictor.predict_image(image, p, pupil_resolution=model.pupil_resolution, cancel=cancel)
    recovered = prediction.vortex_charge
    phase, metadata = prediction.phase, dict(prediction.metadata)
    wrapped = bool(p.vortex_charge or recovered)
    score, rmse = compare_wavefronts(wf.phase, phase, wf.mask, wrapped=wrapped)
    fitted = model.forward(prediction.coefficients, cancel=cancel, vortex_charge=recovered)
    fit_error = float(np.linalg.norm(np.sqrt(fitted) - np.sqrt(image)))
    warnings = list(model.warnings) + metadata["cnn_domain_warnings"]
    if abs(np.asarray(weights)[0]) > 0:
        warnings.append("Noll j=1 piston is unobservable in intensity and is removed from generation and reconstruction.")
    if recovered != p.vortex_charge:
        warnings.append(f"Topological-charge mismatch: generated q={p.vortex_charge}, CNN inferred q={recovered}.")
    if fit_error > .05:
        warnings.append("CNN predicted phase does not closely reproduce the observed camera image; inspect the image fit and training domain.")
    edge = np.ones_like(image, dtype=bool)
    edge[5:-5, 5:-5] = False
    edge_energy = float(image[edge].sum())
    if edge_energy > .01:
        warnings.append(f"{100*edge_energy:.1f}% of camera energy lies in its outer five pixels; finite-window propagation may wrap or clip light.")
    metadata.update({
        "camera_shape": list(image.shape), "sampling_um": p.pixel_um,
        "camera_extent_mm": model.n*p.pixel_um*1e-3, "pupil_resolution": model.pupil_resolution,
        "objective_nyquist_halfwidth_mm": model.objective_nyquist_halfwidth*1e3,
        "numerical_backend": "PyTorch CNN inference; scalar optical forward simulation",
        "spectral_samples": len(model.wavelengths),
        "spectral_wavelengths_nm": (model.wavelengths*1e9).tolist(),
        "f_number_objective": p.objective_focal_mm/p.objective_diameter_mm,
        "f_number_mla": p.mla_focal_mm/(p.mla_pitch_um*1e-3),
        "edge_energy_fraction": edge_energy, "elapsed_seconds": time.perf_counter()-start,
        "image_fit_error": fit_error,
        "similarity_definition": WRAPPED_SIMILARITY_DEFINITION if wrapped else SIMILARITY_DEFINITION,
        "phase_comparison": "wrapped" if wrapped else "unwrapped", "wrapped_phase_comparison": wrapped,
        "input_vortex_charge": int(p.vortex_charge), "vortex_charge_error": int(recovered-p.vortex_charge),
        "input_winding_number": phase_winding_number(wf.phase, wf.mask),
        "reconstructed_winding_number": phase_winding_number(phase, wf.mask),
        "vortex_spectral_convention": "Ideal achromatic exp(i*q*theta); smooth Zernike OPD scales as lambda_center/lambda. Gaussian amplitude; not a Laguerre-Gaussian radial mode.",
        "model": "Scalar paraxial Fourier + Fresnel propagation; shared-focus 4f geometry; ideal lenses; midpoint pixel sampling; no detector noise.",
        "requested_phase_ptp_rad": p.phase_ptp_rad, "actual_phase_ptp_rad": float(np.ptp(wf.phase[wf.mask])),
        "actual_zernike_phase_ptp_rad": float(np.ptp(np.einsum("k,kij->ij", wf.coefficients, model.basis)[wf.mask])),
        "validation_scope": "Synthetic noiseless same-forward-model comparison; CNN generalization depends on its training domain. Not experimental accuracy.",
        "parameters": asdict(p), "relative_weights": np.asarray(weights).tolist(),
    })
    return SimulationResult(wf, image, phase, score, rmse, warnings, metadata, np.r_[0., prediction.coefficients])


def validate_all_cnn(p, predictor, progress=None, cancel=None, result_callback=None):
    model, results = OpticalModel(p), []
    for index, mode in enumerate(MODES):
        _check_cancel(cancel)
        weights = np.zeros(21)
        weights[index] = 1
        report = (lambda message, j=mode.j: progress(f"Zernike {j}/21 · {message}")) if progress else None
        result = simulate_cnn(p, weights, predictor, report, cancel, model=model)
        result.metadata.update(mode_j=mode.j, mode_name=mode.name, validation_kind="zernike")
        results.append(result)
        if result_callback:
            result_callback(index, result)
    return results


def validate_vortex_charges_cnn(p, predictor, progress=None, cancel=None, result_callback=None):
    results = []
    for index, charge in enumerate(range(1, 7)):
        _check_cancel(cancel)
        parameters = replace(p, vortex_charge=charge, phase_ptp_rad=0.)
        report = (lambda message, q=charge: progress(f"Vortex {q}/6 · {message}")) if progress else None
        result = simulate_cnn(parameters, np.zeros(21), predictor, report, cancel)
        result.metadata.update(validation_kind="vortex", validation_charge=charge,
                               validation_name=f"Vortex charge q={charge}", mode_name=f"Pure Gaussian vortex q={charge}")
        results.append(result)
        if result_callback:
            result_callback(index, result)
    return results
