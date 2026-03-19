"""
Threshold-based 3D lung segmentation.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from .morphology import postprocess_lung_mask, remove_border_components


def _looks_normalized(ct: np.ndarray, cfg: Dict) -> bool:
    if "normalized" in cfg:
        return bool(cfg["normalized"])
    return float(ct.max()) <= 20.0 and float(ct.min()) >= -20.0


def _extract_threshold_cfg(cfg: Dict) -> Dict:
    out = {}
    out.update(cfg.get("threshold", {}))

    for k in [
        "lower",
        "upper",
        "normalized_lower",
        "normalized_upper",
        "min_component_size",
        "fill_holes",
        "cleanup_radius",
        "keep_largest_components",
    ]:
        if k in cfg and k not in out:
            out[k] = cfg[k]

    return out


def threshold_segment(ct: np.ndarray, cfg: dict) -> np.ndarray:
    """
    Threshold-based 3D lung segmentation.

    Pipeline
    --------
    1. Threshold air-like voxels.
    2. Remove border-connected outside air.
    3. Postprocess the mask with component filtering, morphology, and hole filling.

    Parameters
    ----------
    ct : np.ndarray
        3D CT volume. May be HU-like or normalized.
    cfg : dict
        Segmentation configuration.

    Returns
    -------
    np.ndarray
        Binary lung mask as uint8.
    """
    if ct.ndim != 3:
        raise ValueError(f"threshold_segment expects a 3D volume, got shape {ct.shape}")

    thr_cfg = _extract_threshold_cfg(cfg)
    post_cfg = cfg.get("postprocess", {})
    is_normalized = _looks_normalized(ct, cfg)

    if is_normalized:
        lower = float(thr_cfg.get("normalized_lower", -1.8))
        upper = float(thr_cfg.get("normalized_upper", -0.2))
    else:
        lower = float(thr_cfg.get("lower", -1000.0))
        upper = float(thr_cfg.get("upper", -400.0))

    min_component_size = int(thr_cfg.get("min_component_size", 500))
    keep_largest = int(
        post_cfg.get("keep_largest_components", thr_cfg.get("keep_largest_components", 2))
    )
    cleanup_radius = int(post_cfg.get("cleanup_radius", thr_cfg.get("cleanup_radius", 2)))
    fill_holes = bool(post_cfg.get("fill_holes", thr_cfg.get("fill_holes", True)))
    fill_holes_mode = str(post_cfg.get("fill_holes_mode", "slice")).lower()

    # 1) Air-like voxels
    mask = (ct >= lower) & (ct <= upper)

    # 2) Remove outside air connected to the border
    mask = remove_border_components(mask)

    # 3) Postprocess into final lung mask
    mask = postprocess_lung_mask(
        mask=mask,
        min_size=min_component_size,
        keep_components=max(1, keep_largest),
        cleanup_radius=cleanup_radius,
        fill_holes=fill_holes,
        fill_holes_mode=fill_holes_mode,
        remove_border=False,
    )

    return mask.astype(np.uint8)