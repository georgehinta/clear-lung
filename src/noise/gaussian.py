# src/noise/gaussian.py
from __future__ import annotations

import numpy as np


def add_gaussian_noise(
    ct_pp: np.ndarray,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Add zero-mean Gaussian noise to a preprocessed CT volume.

    Parameters
    ----------
    ct_pp
        Input preprocessed CT volume (3D ndarray).
    sigma
        Standard deviation of Gaussian noise.
    rng
        Numpy random generator for deterministic sampling.
    """
    ct_pp = ct_pp.astype(np.float32, copy=False)
    if sigma <= 0:
        return ct_pp.copy()

    noise = rng.normal(loc=0.0, scale=float(sigma), size=ct_pp.shape).astype(np.float32)
    return (ct_pp + noise).astype(np.float32)