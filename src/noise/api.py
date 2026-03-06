from __future__ import annotations

from typing import Dict

import numpy as np


def apply_noise(ct_pp: np.ndarray, cfg: Dict) -> np.ndarray:
    noise_type = cfg.get("type", "gaussian")
    level = cfg.get("level", None)
    seed = cfg.get("seed", None)

    if seed is not None:
        np.random.seed(seed)

    ct_noisy = ct_pp.copy().astype(np.float32)

    if level is None:
        return ct_noisy

    if noise_type == "gaussian":
        noise = np.random.normal(loc=0.0, scale=float(level), size=ct_noisy.shape)
        ct_noisy = ct_noisy + noise.astype(np.float32)

    elif noise_type == "poisson":
        shifted = ct_noisy - ct_noisy.min()
        shifted = shifted / (shifted.max() + 1e-8)
        scaled = shifted * max(float(level), 1.0)
        noisy = np.random.poisson(scaled).astype(np.float32)
        ct_noisy = noisy / max(float(level), 1.0)

    return ct_noisy