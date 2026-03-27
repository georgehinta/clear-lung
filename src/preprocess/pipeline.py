from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .hu_conversion import clip_hu
from .normalize import minmax_normalize, zscore_normalize
from .resample import resample_volume


def preprocess_volume(
    ct: np.ndarray,
    spacing: Tuple[float, float, float],
    cfg: Dict,
):
    """Run the standard preprocessing pipeline used by CLEAR-LUNG."""
    ct_pp = clip_hu(
        ct,
        hu_min=cfg.get("hu_clip", {}).get("min", -1000),
        hu_max=cfg.get("hu_clip", {}).get("max", 400),
    )

    target_spacing = tuple(cfg.get("target_spacing", spacing))
    ct_pp, spacing_pp = resample_volume(ct_pp, spacing, target_spacing, order=1)

    norm_method = str(cfg.get("normalization", "zscore")).lower()
    if norm_method == "zscore":
        ct_pp = zscore_normalize(ct_pp)
    elif norm_method == "minmax":
        ct_pp = minmax_normalize(ct_pp)
    elif norm_method in {"none", "identity"}:
        ct_pp = ct_pp.astype(np.float32, copy=False)
    else:
        raise ValueError(f"Unsupported normalization method: {norm_method}")

    return ct_pp.astype(np.float32), spacing_pp
