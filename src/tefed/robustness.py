"""One-factor input perturbations for frozen Hard-view evaluation."""
from __future__ import annotations

from hashlib import sha256
import json

LEVELS = {
    "brightness": (0.5, 0.75, 1, 1.25),
    "blur": (0, 1, 2, 3, 4),
    "depth_dropout": (0, 0.1, 0.2, 0.3, 0.4),
    "nir_noise": (0, 0.02, 0.04, 0.06, 0.08),
    "modalities": ("rgb", "rgb+depth", "rgb+nir", "rgb+depth+nir"),
}
PRESETS = {f"{family}={level}": (family, level)
           for family, levels in LEVELS.items() for level in levels}


def hard_preset(config):
    evaluation = config.get("evaluation", {})
    if "hard_preset" not in evaluation:
        return None
    name = evaluation["hard_preset"]
    if not isinstance(name, str) or name not in PRESETS:
        raise ValueError(f"Unknown evaluation.hard_preset: {name!r}")
    if "hard" not in evaluation.get("views", ["hard"]):
        raise ValueError("evaluation.hard_preset requires the hard view")
    family, _ = PRESETS[name]
    if family not in {"brightness", "blur"}:
        if config.get("task", "tomato") != "tomato":
            raise ValueError(f"{family} requires Tomato inputs")
        if config.get("model", {}).get("disable_auxiliary") and name != "modalities=rgb":
            raise ValueError(f"{name} requires enabled auxiliary inputs")
    return name


def _blur(rgb, sigma):
    """Separable Gaussian with radius ceil(3*sigma), excluding the reflected endpoint."""
    import numpy as np

    if not sigma:
        return rgb
    radius = int(np.ceil(3 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    image = rgb.astype(np.float64)
    for axis in (0, 1):
        padding = [(0, 0)] * 3
        padding[axis] = (radius, radius)
        padded = np.pad(image, padding, mode="reflect")
        windows = np.lib.stride_tricks.sliding_window_view(padded, len(kernel), axis=axis)
        image = np.einsum("...k,k->...", windows, kernel)
    return np.rint(image).clip(0, 255).astype(np.uint8)


def apply_hard_preset(sample, name, seed):
    """Transform sensor arrays after letterboxing. Never read labels or detections."""
    import numpy as np
    from .depth import clean_depth

    family, level = PRESETS[name]
    identity = str(sample["id"])
    # One base draw per block, observation and factor across methods and severities.
    key = json.dumps([int(seed), identity, family], separators=(",", ":")).encode()
    rng = np.random.default_rng(int.from_bytes(sha256(key).digest()[:8], "little"))
    out = dict(sample)
    if family == "brightness":
        out["rgb"] = np.clip(sample["rgb"].astype(np.float32) * level, 0, 255).astype(np.uint8)
    elif family == "blur":
        out["rgb"] = _blur(sample["rgb"], level)
    elif family == "depth_dropout":
        if sample.get("depth") is None:
            raise ValueError("depth_dropout requires a depth image")
        depth, valid = clean_depth(sample["depth"], sample.get("depth_validity"))
        valid &= rng.random(depth.shape) >= level
        depth[~valid] = 0
        out.update(depth=depth, depth_validity=valid)
    elif family == "nir_noise":
        nir = sample.get("nir")
        if nir is None or nir.dtype != np.uint8:
            raise ValueError("nir_noise requires a prepared uint8 NIR image")
        noisy = nir + rng.standard_normal(nir.shape) * (255 * level)
        out["nir"] = np.rint(noisy).clip(0, 255).astype(np.uint8)
    elif family == "modalities":
        enabled = ["RGB"]
        for channel, tag in (("depth", "D"), ("nir", "NIR")):
            if channel in level.split("+"):
                if sample.get(channel) is None:
                    raise ValueError(f"{name} requires a {channel} image")
                enabled.append(tag)
            else:
                out[channel] = None
        if out["depth"] is None:
            out["depth_validity"] = None
        out["enabled_modalities"] = enabled
    out["meta"] = {**sample.get("meta", {}), "hard_input": {
        "identity": identity, "seed": int(seed), "preset": name}}
    return out
