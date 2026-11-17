"""Batched Torch implementation of the calibrated scalar optical forward model.

The NumPy OpticalModel supplies the physical grids and complex propagation
matrices. No geometric approximations or learned surrogate replace propagation.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from ..optics import OpticalModel, Parameters


HARDWARE_FIELDS = (
    "objective_diameter_mm", "objective_focal_mm", "mla_pitch_um", "mla_focal_mm",
    "beam_diameter_mm", "pixel_um", "wavelength_nm", "bandwidth_nm",
)


def parameters_to_hardware(parameters: Parameters) -> np.ndarray:
    """Raw physical calibration only: deliberately exclude charge and phase PTP."""
    return np.asarray([getattr(parameters, field) for field in HARDWARE_FIELDS], dtype=np.float32)


def preprocess_images(images, size: int = 128) -> torch.Tensor:
    """Area-resize raw intensities, then return sqrt/log mean-normalized channels.

    Accept HxW, BxHxW or Bx1xHxW, returning Bx2xsizexsize. Calibration remains a
    separate vector. Neither generating charge nor phase magnitude is an input.
    """
    image = torch.as_tensor(images)
    if not image.is_floating_point() or image.dtype in (torch.float16, torch.bfloat16):
        image = image.float()
    if image.ndim == 2:
        image = image[None, None]
    elif image.ndim == 3:
        image = image[:, None]
    if image.ndim != 4 or image.shape[1] != 1:
        raise ValueError("Raw camera images must have shape HxW, BxHxW, or Bx1xHxW.")
    if size <= 0 or int(size) != size:
        raise ValueError("Image size must be a positive integer.")
    if not bool(torch.isfinite(image).all()) or bool((image < 0).any()):
        raise ValueError("Raw camera intensity must be finite and nonnegative.")
    image = F.interpolate(image, size=(int(size), int(size)), mode="area")
    mean = image.mean(dim=(-2, -1), keepdim=True)
    if bool((mean <= 0).any()):
        raise ValueError("Each camera image must contain positive sampled energy.")
    normalized = image / mean
    return torch.cat((torch.sqrt(normalized), torch.log1p(normalized)), dim=1)


class TorchOpticalModel:
    """Batched physical propagation on CPU or CUDA, with explicit charge labels.

    float64 reproduces the reference calculation closely; float32 is intended
    for bulk synthetic-data generation and must be checked against that reference.
    Coefficients are the twenty Noll j2..21 values in radians at the central
    wavelength. Charge is an integer0..6; its azimuthal factor is achromatic.
    """
    def __init__(self, model: OpticalModel | Parameters, *, device="cpu",
                 precision="float32", pupil_resolution=80, camera_min=192):
        if precision not in ("float32", "float64"):
            raise ValueError("precision must be float32 or float64.")
        self.reference = (model if isinstance(model, OpticalModel) else
                          OpticalModel(model, pupil_resolution=pupil_resolution, camera_min=camera_min))
        self.device = torch.device(device)
        self.precision = precision
        self.real_dtype = torch.float64 if precision == "float64" else torch.float32
        self.complex_dtype = torch.complex128 if precision == "float64" else torch.complex64
        self.n = self.reference.n
        self.basis = self._tensor(self.reference.basis[1:], self.real_dtype)
        self.theta = self._tensor(self.reference.theta, self.real_dtype)
        self.amplitude = self._tensor(np.sqrt(self.reference.intensity), self.real_dtype)
        self.center = self._tensor(self.reference.vortex_center, torch.bool)
        self.transforms = [
            (self._tensor(mat, self.complex_dtype), self._tensor(transfer, self.complex_dtype),
             self._tensor(lens, self.complex_dtype), float(scale), float(weight))
            for weight, (mat, transfer, lens, scale)
            in zip(self.reference.spectral_weights, self.reference.transforms)
        ]

    def _tensor(self, array, dtype):
        return torch.as_tensor(np.asarray(array).copy(), dtype=dtype, device=self.device)

    @staticmethod
    def _propagate(field, transfer):
        return torch.fft.ifft2(torch.fft.fft2(field)*transfer)

    def forward(self, coefficients, charges) -> torch.Tensor:
        coeff = torch.as_tensor(coefficients, dtype=self.real_dtype, device=self.device)
        if coeff.ndim == 1:
            coeff = coeff[None]
        if coeff.ndim != 2 or coeff.shape[1] != 20 or not bool(torch.isfinite(coeff).all()):
            raise ValueError("Expected finite coefficients with shape Bx20 (Noll j2..21).")
        charge = torch.as_tensor(charges, device=self.device)
        if charge.ndim == 0:
            charge = charge.expand(coeff.shape[0])
        if (charge.ndim != 1 or len(charge) != len(coeff) or
                not bool(torch.isfinite(charge).all()) or
                bool(((charge < 0) | (charge > 6) | (charge != charge.round())).any())):
            raise ValueError("Expected one integer charge0..6 per coefficient vector.")
        charge = charge.to(self.real_dtype)
        phase = torch.einsum("bk,kij->bij", coeff, self.basis)
        amplitude = self.amplitude[None] * ~(self.center[None] & (charge[:, None, None] != 0))
        raw = torch.zeros((len(coeff), self.n, self.n), dtype=self.real_dtype, device=self.device)
        for mat, transfer, lens, spectral_scale, spectral_weight in self.transforms:
            angle = spectral_scale*phase + charge[:, None, None]*self.theta
            pupil = amplitude*torch.exp(1j*angle)
            focus = torch.matmul(torch.matmul(mat, pupil), mat.T)
            mla = self._propagate(focus, transfer)
            camera = self._propagate(mla*lens, transfer)
            raw = raw + spectral_weight*camera.abs().square()
        energy = raw.sum(dim=(-2, -1), keepdim=True)
        if not bool(torch.isfinite(energy).all()) or bool((energy <= 1e-30).any()):
            raise ValueError("No finite sampled energy reaches the camera.")
        return raw / energy

    __call__ = forward
