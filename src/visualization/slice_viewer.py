from __future__ import annotations

import numpy as np


def choose_mid_slice(volume: np.ndarray) -> int:
    if volume.ndim != 3:
        raise ValueError("choose_mid_slice expects a 3D volume")
    return volume.shape[0] // 2
