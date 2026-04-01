from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.ndimage import zoom


def resample_volume(
    volume: np.ndarray,
    spacing: Tuple[float, float, float],
    target_spacing: Tuple[float, float, float],
    order: int = 1,
) -> tuple[np.ndarray, Tuple[float, float, float]]:
    """Resample a 3D volume from one spacing to another."""
    spacing_arr = np.asarray(spacing, dtype=np.float32)
    target_arr = np.asarray(target_spacing, dtype=np.float32)

    if np.allclose(spacing_arr, target_arr):
        return volume.astype(np.float32, copy=True), tuple(float(x) for x in spacing)

    scale_factors = spacing_arr / target_arr
    new_shape = np.maximum(1, np.round(np.asarray(volume.shape) * scale_factors).astype(int))
    zoom_factors = new_shape / np.asarray(volume.shape)
    out = zoom(volume.astype(np.float32, copy=False), zoom_factors, order=order, mode="nearest")
    return out.astype(np.float32), tuple(float(x) for x in target_arr)
