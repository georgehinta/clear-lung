from __future__ import annotations

import numpy as np


def zscore_normalize(ct: np.ndarray) -> np.ndarray:
    ct = ct.astype(np.float32, copy=False)
    std = float(ct.std())
    if std <= 1e-8:
        return np.zeros_like(ct, dtype=np.float32)
    return ((ct - float(ct.mean())) / std).astype(np.float32)


def minmax_normalize(ct: np.ndarray) -> np.ndarray:
    ct = ct.astype(np.float32, copy=False)
    vmin, vmax = float(ct.min()), float(ct.max())
    span = vmax - vmin
    if span <= 1e-8:
        return np.zeros_like(ct, dtype=np.float32)
    return ((ct - vmin) / span).astype(np.float32)
