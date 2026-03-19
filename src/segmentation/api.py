"""
Segmentation API - Main entry point for the lung seg.
It gives the unified segment_lung(ct_in, cfg) -> mask_pred interface

Author: Jea Oh
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np

from .region_grow import region_grow_segment
from .threshold import threshold_segment


def segment_lung(ct_in: np.ndarray, cfg: Optional[Dict] = None) -> np.ndarray:
    """
    Run the selected lung segmentation method on a 3D CT volume.

    Args:
        ct_in: 3D CT volume as a NumPy array with shape (z, y, x)
        cfg: segmentation configuration dictionary

    Returns:
        Binary predicted lung mask with the same shape as ct_in
    """
    if ct_in.ndim != 3:
        raise ValueError(f"3D CT volume is expected, but got {ct_in.shape}")

    if cfg is None:
        cfg = get_default_config()

    method = str(cfg.get("method", "threshold")).lower()

    if method == "threshold":
        mask = threshold_segment(ct_in, cfg)
    elif method in {"region_grow", "region-grow", "regiongrow"}:
        mask = region_grow_segment(ct_in, cfg)
    else:
        raise ValueError(f"Unknown segmentation method: {method}")

    return mask.astype(np.uint8)


# Default Configuration
def get_default_config(method: str = "threshold", normalized: bool = False) -> Dict:
    """Return a reasonable default segmentation config for this project."""
    method = method.lower()
    cfg: Dict = {
        "method": method,
        "normalized": normalized,
        "threshold": {
            "lower": -1000.0,
            "upper": -400.0,
            "normalized_lower": -1.8,
            "normalized_upper": -0.2,
            "min_component_size": 500,
        },
        "postprocess": {
            "keep_largest_components": 2,
            "morphological_cleanup": True,
            "cleanup_radius": 2,
            "fill_holes": True,
            "fill_holes_mode": "slice",
            "remove_small_objects": True,
        },
        "region_grow": {
            "allowed_lower": -1000.0 if not normalized else -2.2,
            "allowed_upper": -250.0 if not normalized else 0.2,
            "intensity_tolerance": 120.0 if not normalized else 0.35,
            "num_seed_components": 2,
            "min_component_size": 500,
        },
    }
    return cfg


def save_overlay_figure(
    ct_slice: np.ndarray,
    mask_slice: np.ndarray,
    save_path: str,
    title: str = "CT slice and mask contour",
) -> None:
    """Save a single-slice CT image with segmentation contour overlay."""
    import matplotlib.pyplot as plt
    from skimage import measure as sk_measure

    if ct_slice.ndim != 2 or mask_slice.ndim != 2:
        raise ValueError("save_overlay_figure expects 2D ct_slice and mask_slice")

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    ct_view = ct_slice.astype(np.float32)
    ct_view = np.clip(ct_view, np.percentile(ct_view, 1), np.percentile(ct_view, 99))

    plt.figure(figsize=(6, 6))
    plt.imshow(ct_view, cmap="gray")
    contours = sk_measure.find_contours(mask_slice.astype(float), 0.5)
    for contour in contours:
        plt.plot(contour[:, 1], contour[:, 0], linewidth=1.5)
    plt.axis("off")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def save_multi_slice_overlay(
    ct_volume: np.ndarray,
    mask_volume: np.ndarray,
    save_path: str,
    num_slices: int = 6,
    title: str = "Lung segmentation results",
) -> None:
    """Save a panel of evenly spaced CT slices with mask contours."""
    import matplotlib.pyplot as plt
    from skimage import measure as sk_measure

    if ct_volume.ndim != 3 or mask_volume.ndim != 3:
        raise ValueError("save_multi_slice_overlay expects 3D ct_volume and mask_volume")

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    depth = ct_volume.shape[0]
    num_slices = max(1, min(num_slices, depth))
    slice_ids = np.linspace(0, depth - 1, num_slices, dtype=int)

    fig, axes = plt.subplots(1, num_slices, figsize=(3 * num_slices, 4))
    if num_slices == 1:
        axes = [axes]

    for ax, z in zip(axes, slice_ids):
        ct_slice = ct_volume[z].astype(np.float32)
        ct_slice = np.clip(ct_slice, np.percentile(ct_slice, 1), np.percentile(ct_slice, 99))
        ax.imshow(ct_slice, cmap="gray")
        contours = sk_measure.find_contours(mask_volume[z].astype(float), 0.5)
        for contour in contours:
            ax.plot(contour[:, 1], contour[:, 0], linewidth=1.0)
        ax.set_title(f"z={z}")
        ax.axis("off")

    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)