"""Convolutional encoder, hardware FiLM layers, and charge/modal output heads.

The network receives camera intensity and eight physical calibration values.
Neither the generating charge nor requested phase amplitude is an input. The
twenty predicted coefficients and classified charge define a wavefront in the
same explicitly limited basis as the simulator; this is not unrestricted phase
map recovery. Piston is unobservable and is excluded from the learned targets.
"""
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

ARCHITECTURES = {
    "tiny": {"channels": [12, 24, 48, 64], "depth": 1, "hidden": 192},
    "compact": {"channels": [16, 32, 64, 96], "depth": 2, "hidden": 256},
    "residual": {"channels": [24, 48, 96, 128], "depth": 2, "hidden": 384},
}
HARDWARE_REFERENCE = [10., 400., 150., 5., 8., 5., 633., 1.]


class EncoderBlock(nn.Module):
    def __init__(self, cin, cout, depth, residual=False):
        super().__init__()
        self.down = nn.Sequential(nn.Conv2d(cin, cout, 3, stride=2, padding=1),
                                  nn.GroupNorm(4, cout), nn.SiLU())
        self.extra = nn.Sequential(*[layer for _ in range(depth - 1) for layer in
            (nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(4, cout), nn.SiLU())])
        self.residual = residual and depth > 1

    def forward(self, x):
        x = self.down(x)
        y = self.extra(x)
        return (x + y) / 2 ** .5 if self.residual else y


class PlenopticCNN(nn.Module):
    """forward(images[B,2,128,128], raw_hardware[B,8]) returns SI-free rad targets."""
    def __init__(self, config=None):
        super().__init__()
        config = dict(config or {})
        architecture = config.get("architecture", "compact")
        if architecture not in ARCHITECTURES:
            raise ValueError(f"Unknown CNN architecture: {architecture}")
        spec = ARCHITECTURES[architecture]
        self.config = {"architecture": architecture,
                       "conditioning": bool(config.get("conditioning", True)),
                       "coeff_scales": list(config.get("coeff_scales", [.3] * 20)),
                       "image_size": 128, "image_channels": 2}
        if len(self.config["coeff_scales"]) != 20 or min(self.config["coeff_scales"]) <= 0:
            raise ValueError("Twenty strictly positive coefficient scales are required.")
        self.register_buffer("coeff_scale", torch.tensor(self.config["coeff_scales"], dtype=torch.float32))
        self.register_buffer("hardware_reference", torch.tensor(HARDWARE_REFERENCE))
        self.hardware_encoder = nn.Sequential(nn.Linear(8, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.blocks, self.film = nn.ModuleList(), nn.ModuleList()
        cin = 2
        for cout in spec["channels"]:
            self.blocks.append(EncoderBlock(cin, cout, spec["depth"], architecture == "residual"))
            self.film.append(nn.Linear(64, 2 * cout))
            cin = cout
        self.head = nn.Sequential(nn.Linear(cin * 4 * 4 + 64, spec["hidden"]), nn.SiLU(),
                                  nn.Dropout(.05), nn.Linear(spec["hidden"], spec["hidden"] // 2), nn.SiLU())
        self.coefficient_head = nn.Linear(spec["hidden"] // 2, 20)
        self.charge_head = nn.Linear(spec["hidden"] // 2, 7)

    def forward(self, images, hardware):
        if images.ndim != 4 or images.shape[1:] != (2, 128, 128):
            raise ValueError("CNN expects [batch, 2, 128, 128] preprocessed camera images.")
        if hardware.shape != (images.shape[0], 8):
            raise ValueError("CNN expects exactly eight physical hardware values per image.")
        if self.config["conditioning"]:
            ratios = hardware / self.hardware_reference
            normalized = torch.cat((torch.log(ratios[:, :7].clamp_min(1e-12)),
                                    torch.log1p(ratios[:, 7:8].clamp_min(0))), dim=1)
            h = self.hardware_encoder(normalized)
        else:
            # True ablation: no hardware information through FiLM OR output head.
            h = images.new_zeros((images.shape[0], 64))
        x = images
        for block, film in zip(self.blocks, self.film):
            x = block(x)
            if self.config["conditioning"]:
                gamma, beta = film(h).chunk(2, dim=1)
                x = x * (1 + .1 * torch.tanh(gamma)[:, :, None, None]) + .1 * beta[:, :, None, None]
        x = F.adaptive_avg_pool2d(x, (4, 4)).flatten(1)
        features = self.head(torch.cat((x, h), dim=1))
        return {"coefficients": self.coefficient_head(features) * self.coeff_scale,
                "charge_logits": self.charge_head(features)}


def load_checkpoint(path, device="cpu"):
    """Read only tensor/primitive checkpoint content; never fall back to an inverse."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"CNN checkpoint not found: {path}. Train a model or load a checkpoint.")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Unsupported CNN checkpoint schema.")
    model = PlenopticCNN(payload["config"])
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device).eval()
    return model, payload


def complexity(model):
    """Exact Conv2d/Linear multiply-accumulate count for one 128px image.

    This is a reproducible dominant-operation estimate, not a hardware counter.
    Two real FLOPs per MAC. Bias, normalization, activation, FiLM elementwise,
    pooling, image preprocessing and phase synthesis are excluded explicitly.
    """
    rows, hooks = [], []
    def hook(module, inputs, output):
        if isinstance(module, nn.Conv2d):
            macs = output.numel() * (module.in_channels // module.groups) * module.kernel_size[0] * module.kernel_size[1]
        else:
            macs = output.numel() * module.in_features
        rows.append({"layer": type(module).__name__, "macs": int(macs)})
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            hooks.append(module.register_forward_hook(hook))
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    try:
        with torch.inference_mode():
            model(torch.zeros(1, 2, 128, 128, device=device),
                  torch.tensor([HARDWARE_REFERENCE], device=device))
    finally:
        for handle in hooks:
            handle.remove()
        model.train(was_training)
    macs = sum(row["macs"] for row in rows)
    return {"parameters": sum(p.numel() for p in model.parameters()), "macs": macs,
            "flops": 2 * macs, "input_shape": [1, 2, 128, 128], "layers": rows,
            "convention": "2 real FLOPs per Conv2d/Linear MAC; executed layers only",
            "excluded": "bias, normalization, activations, FiLM elementwise, pooling, preprocessing, phase synthesis"}
