from __future__ import annotations

import numpy as np


def clip_hu(ct: np.ndarray, hu_min: float = -1000.0, hu_max: float = 400.0) -> np.ndarray:
    """Clip CT values to a lung-relevant Hounsfield Unit range."""
    return np.clip(ct.astype(np.float32, copy=False), float(hu_min), float(hu_max)).astype(np.float32)
