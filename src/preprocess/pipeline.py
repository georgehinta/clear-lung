from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.ndimage import zoom


def preprocess_volume(
    ct: np.ndarray,
    spacing: Tuple[float, float, float],
    cfg: Dict,
):
    """
    Full preprocessing pipeline:
    - HU clip
    - Resample to target spacing
    - z-score or min-max normalization
    - returns updated spacing
    """
    ct_pp = ct.copy().astype(np.float32)

    # HU clipping
    hu_cfg = cfg.get("hu_clip", {})
    hu_min = hu_cfg.get("min", -1000)
    hu_max = hu_cfg.get("max", 400)
    ct_pp = np.clip(ct_pp, hu_min, hu_max)

    # Resampling
    target_spacing = cfg.get("target_spacing", spacing)
    if target_spacing != spacing:
        scale_factors = np.array(spacing) / np.array(target_spacing)
        new_shape = np.round(np.array(ct_pp.shape) * scale_factors).astype(int)
        zoom_factors = np.array(new_shape) / np.array(ct_pp.shape)
        ct_pp = zoom(ct_pp, zoom_factors, order=1, mode='nearest')
        spacing = tuple(target_spacing)

    # Normalization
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