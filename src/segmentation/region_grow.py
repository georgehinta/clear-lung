"""
Region-growing 3D lung segmentation using threshold seeds.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from skimage import morphology

from .morphology import postprocess_lung_mask
from .threshold import threshold_segment

Seed = Tuple[int, int, int]


def _neighbors_6(z: int, y: int, x: int, shape: Sequence[int]) -> Iterable[Seed]:
    d, h, w = shape

    if z > 0:
        yield (z - 1, y, x)
    if z + 1 < d:
        yield (z + 1, y, x)
    if y > 0:
        yield (z, y - 1, x)
    if y + 1 < h:
        yield (z, y + 1, x)
    if x > 0:
        yield (z, y, x - 1)
    if x + 1 < w:
        yield (z, y, x + 1)


def _component_centers(mask: np.ndarray, k: int = 2) -> List[Seed]:
    from scipy import ndimage as ndi

    labeled, num = ndi.label(mask)
    if num == 0:
        return []

    sizes = ndi.sum(mask, labeled, index=np.arange(1, num + 1))
    keep = np.argsort(sizes)[::-1][:k] + 1

    centers: List[Seed] = []
    for lbl in keep:
        coords = np.argwhere(labeled == lbl)
        if coords.size == 0:
            continue
        center = tuple(np.round(coords.mean(axis=0)).astype(int).tolist())
        centers.append(center)

    return centers


def _region_grow_from_seeds(
    ct: np.ndarray,
    seeds: Sequence[Seed],
    allowed_mask: np.ndarray,
    intensity_tolerance: float,
    max_voxels: Optional[int] = None,
) -> np.ndarray:
    grown = np.zeros(ct.shape, dtype=bool)
    visited = np.zeros(ct.shape, dtype=bool)

    q: deque[Seed] = deque()
    seed_values = []

    for s in seeds:
        z, y, x = s
        if not allowed_mask[z, y, x]:
            continue
        q.append(s)
        visited[z, y, x] = True
        grown[z, y, x] = True
        seed_values.append(float(ct[z, y, x]))

    if not seed_values:
        return grown

    running_mean = float(np.mean(seed_values))
    count = int(len(seed_values))

    while q:
        if max_voxels is not None and count >= max_voxels:
            break

        z, y, x = q.popleft()

        for nz, ny, nx in _neighbors_6(z, y, x, ct.shape):
            if visited[nz, ny, nx]:
                continue

            visited[nz, ny, nx] = True

            if not allowed_mask[nz, ny, nx]:
                continue

            val = float(ct[nz, ny, nx])
            if abs(val - running_mean) <= intensity_tolerance:
                grown[nz, ny, nx] = True
                q.append((nz, ny, nx))
                count += 1
                running_mean += (val - running_mean) / count

    return grown


def region_grow_segment(ct: np.ndarray, cfg: Dict) -> np.ndarray:
    """
    Region-growing lung segmentation using threshold-based automatic seeds.

    Strategy
    --------
    1. Compute an initial threshold lung mask.
    2. Use centers of the largest components as seeds.
    3. Grow within an allowed air-like intensity range.
    4. Postprocess the grown mask.
    """
    if ct.ndim != 3:
        raise ValueError(f"region_grow_segment expects a 3D volume, got shape {ct.shape}")

    rg_cfg = cfg.get("region_grow", {})
    post_cfg = cfg.get("postprocess", {})

    threshold_mask = threshold_segment(ct, cfg).astype(bool)
    if not np.any(threshold_mask):
        return threshold_mask.astype(np.uint8)

    normalized = bool(cfg.get("normalized", False))
    thr_cfg = cfg.get("threshold", {})

    if normalized:
        allowed_lower = float(rg_cfg.get("allowed_lower", -2.2))
        allowed_upper = float(rg_cfg.get("allowed_upper", 0.2))
        tolerance = float(rg_cfg.get("intensity_tolerance", 0.35))
    else:
        allowed_lower = float(rg_cfg.get("allowed_lower", thr_cfg.get("lower", -1000.0)))
        allowed_upper = float(rg_cfg.get("allowed_upper", -250.0))
        tolerance = float(rg_cfg.get("intensity_tolerance", 120.0))

    allowed_mask = (ct >= allowed_lower) & (ct <= allowed_upper)
    allowed_mask &= morphology.dilation(threshold_mask, morphology.ball(2)) | threshold_mask

    seeds = rg_cfg.get("seeds")
    if seeds is None:
        seeds = _component_centers(
            threshold_mask,
            k=int(rg_cfg.get("num_seed_components", 2)),
        )

    grown = _region_grow_from_seeds(
        ct=ct,
        seeds=seeds,
        allowed_mask=allowed_mask,
        intensity_tolerance=tolerance,
        max_voxels=rg_cfg.get("max_voxels"),
    )

    grown = postprocess_lung_mask(
        mask=grown,
        min_size=int(rg_cfg.get("min_component_size", 500)),
        keep_components=2,
        cleanup_radius=int(post_cfg.get("cleanup_radius", 2)),
        fill_holes=True,
        fill_holes_mode=str(post_cfg.get("fill_holes_mode", "3d")),
        remove_border=False,
    )

    return grown.astype(np.uint8)