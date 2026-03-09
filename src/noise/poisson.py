# src/noise/poisson.py
from __future__ import annotations

import numpy as np


def add_poisson_noise(
    ct_pp: np.ndarray,
    level: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Add Poisson-like noise to a preprocessed CT volume.

    Strategy:
    1) Shift and normalize data into [0, 1]
    2) Scale by `level` to define Poisson lambda
    3) Sample Poisson and map back to original value range

    Parameters
    ----------
    ct_pp
        Input preprocessed CT volume (3D ndarray).
    level
        Noise intensity scaling (> 0).
    rng
        Numpy random generator for deterministic sampling.
    """
    ct_pp = ct_pp.astype(np.float32, copy=False)
    level = float(level)
    if level <= 0:
        return ct_pp.copy()

    v_min = float(ct_pp.min())
    v_max = float(ct_pp.max())
    span = v_max - v_min

    if span <= 1e-8:
        return ct_pp.copy()

    norm = (ct_pp - v_min) / span
    lam = np.clip(norm * level, 0.0, None)
    noisy_counts = rng.poisson(lam).astype(np.float32)
    noisy_norm = noisy_counts / level
    noisy = noisy_norm * span + v_min
    return noisy.astype(np.float32)