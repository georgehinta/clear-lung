from __future__ import annotations

from typing import Dict

import numpy as np


def segment_lung(ct_in: np.ndarray, cfg: Dict) -> np.ndarray:
    """
    Minimal segmentation stub:
    simple thresholding only.
    """
    threshold_cfg = cfg.get("threshold", {})
    lower = threshold_cfg.get("lower", -1.0)
    upper = threshold_cfg.get("upper", 0.5)

    mask = ((ct_in >= lower) & (ct_in <= upper)).astype(np.uint8)
    return mask