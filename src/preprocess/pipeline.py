from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def preprocess_volume(
    ct: np.ndarray,
    spacing: Tuple[float, float, float],
    cfg: Dict,
):
    """
    Minimal preprocessing stub:
    - HU clip
    - z-score or min-max normalization
    - returns unchanged spacing for now
    """
    ct_pp = ct.copy().astype(np.float32)

    hu_cfg = cfg.get("hu_clip", {})
    hu_min = hu_cfg.get("min", -1000)
    hu_max = hu_cfg.get("max", 400)
    ct_pp = np.clip(ct_pp, hu_min, hu_max)

    norm_method = cfg.get("normalization", "zscore")

    if norm_method == "zscore":
        mean = float(ct_pp.mean())
        std = float(ct_pp.std()) + 1e-8
        ct_pp = (ct_pp - mean) / std
    elif norm_method == "minmax":
        mn = float(ct_pp.min())
        mx = float(ct_pp.max())
        ct_pp = (ct_pp - mn) / (mx - mn + 1e-8)

    return ct_pp, spacing