"""
Morphology utilities for 3D lung segmentation post-processing.

Author: Jea Oh
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import ndimage as ndi
from skimage import morphology


def remove_border_components(mask: np.ndarray) -> np.ndarray:
    """
    Remove connected components that touch the in-plane image border.
    Useful for removing outside air connected to the scan boundary.
    """
    if mask.ndim != 3:
        raise ValueError(f"remove_border_components expects 3D input, got {mask.shape}")

    labeled, num = ndi.label(mask)
    if num == 0:
        return mask.astype(bool)

    border_labels = set()
    border_labels.update(np.unique(labeled[:, 0, :]))
    border_labels.update(np.unique(labeled[:, -1, :]))
    border_labels.update(np.unique(labeled[:, :, 0]))
    border_labels.update(np.unique(labeled[:, :, -1]))
    border_labels.discard(0)

    if not border_labels:
        return mask.astype(bool)

    cleaned = (labeled != 0) & np.isin(labeled, list(border_labels), invert=True)
    return cleaned.astype(bool)


def keep_largest_components(mask: np.ndarray, k: int = 2) -> np.ndarray:
    """
    Keep only the k largest connected components.
    For lung segmentation, k=2 usually corresponds to left and right lung.
    """
    if mask.ndim != 3:
        raise ValueError(f"keep_largest_components expects 3D input, got {mask.shape}")

    labeled, num = ndi.label(mask)
    if num == 0:
        return mask.astype(bool)
    if num <= k:
        return mask.astype(bool)

    sizes = ndi.sum(mask, labeled, index=np.arange(1, num + 1))
    keep_labels = np.argsort(sizes)[::-1][:k] + 1
    kept = np.isin(labeled, keep_labels)
    return kept.astype(bool)


def fill_holes_3d(mask: np.ndarray) -> np.ndarray:
    """Fill holes in the full 3D mask."""
    if mask.ndim != 3:
        raise ValueError(f"fill_holes_3d expects 3D input, got {mask.shape}")
    return ndi.binary_fill_holes(mask).astype(bool)


def fill_holes_per_slice(mask: np.ndarray) -> np.ndarray:
    """Fill holes slice-by-slice in axial direction."""
    if mask.ndim != 3:
        raise ValueError(f"fill_holes_per_slice expects 3D input, got {mask.shape}")

    filled = np.zeros_like(mask, dtype=bool)
    for z in range(mask.shape[0]):
        filled[z] = ndi.binary_fill_holes(mask[z])
    return filled


def morphological_cleanup(
    mask: np.ndarray,
    cleanup_radius: int = 2,
    do_opening: bool = True,
    do_closing: bool = True,
) -> np.ndarray:
    """
    Apply morphological opening/closing to smooth the mask.
    """
    if mask.ndim != 3:
        raise ValueError(f"morphological_cleanup expects 3D input, got {mask.shape}")

    cleaned = mask.astype(bool)

    if cleanup_radius > 0:
        selem = morphology.ball(cleanup_radius)

        if do_closing:
            cleaned = morphology.closing(cleaned, selem)

        if do_opening:
            cleaned = morphology.opening(cleaned, morphology.ball(1))

    return cleaned.astype(bool)


def remove_small_components(mask: np.ndarray, min_size: int = 500) -> np.ndarray:
    """Remove connected components smaller than min_size voxels."""
    if mask.ndim != 3:
        raise ValueError(f"remove_small_components expects 3D input, got {mask.shape}")

    labeled, num = ndi.label(mask.astype(bool))
    if num == 0:
        return mask.astype(bool)

    sizes = ndi.sum(mask.astype(bool), labeled, index=np.arange(1, num + 1))
    keep_labels = [idx + 1 for idx, size in enumerate(sizes) if size >= min_size]
    if not keep_labels:
        return np.zeros_like(mask, dtype=bool)
    return np.isin(labeled, keep_labels)


def postprocess_lung_mask(
    mask: np.ndarray,
    min_size: int = 500,
    keep_components: int = 2,
    cleanup_radius: int = 2,
    fill_holes: bool = True,
    fill_holes_mode: str = "slice",
    remove_border: bool = False,
) -> np.ndarray:
    """
    Full post-processing pipeline for a predicted lung mask.

    Steps
    -----
    1. Optional border-component removal
    2. Remove small components
    3. Keep largest components
    4. Morphological cleanup
    5. Hole filling
    6. Final component filtering
    """
    if mask.ndim != 3:
        raise ValueError(f"postprocess_lung_mask expects 3D input, got {mask.shape}")

    out = mask.astype(bool)

    if remove_border:
        out = remove_border_components(out)

    out = remove_small_components(out, min_size=min_size)
    out = keep_largest_components(out, k=max(1, keep_components))
    out = morphological_cleanup(out, cleanup_radius=cleanup_radius)

    if fill_holes:
        if fill_holes_mode.lower() == "3d":
            out = fill_holes_3d(out)
        else:
            out = fill_holes_per_slice(out)

    out = remove_small_components(out, min_size=min_size)
    out = keep_largest_components(out, k=max(1, keep_components))

    return out.astype(np.uint8)