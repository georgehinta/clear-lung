from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from dataclasses import dataclass


@dataclass
class CaseData:
    case_id: str
    ct: np.ndarray
    mask_gt: np.ndarray
    spacing: Tuple[float, float, float]
    meta: Dict[str, Any]


def load_processed_case(processed_root: Path, case_id: str) -> CaseData:
    case_dir = processed_root / case_id

    ct_path_npy = case_dir / "ct.npy"
    mask_path_npy = case_dir / "mask.npy"
    meta_path = case_dir / "meta.json"

    # If real processed files exist, load them
    if ct_path_npy.exists() and mask_path_npy.exists():
        ct = np.load(ct_path_npy).astype(np.float32)
        mask_gt = np.load(mask_path_npy).astype(np.uint8)

        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            spacing = tuple(meta.get("spacing", [1.5, 1.5, 1.5]))
        else:
            meta = {}
            spacing = (1.5, 1.5, 1.5)

        return CaseData(
            case_id=case_id,
            ct=ct,
            mask_gt=mask_gt,
            spacing=spacing,
            meta=meta,
        )

    # Otherwise create dummy data so the pipeline can run
    z, y, x = 32, 128, 128
    ct = np.random.normal(loc=-700, scale=150, size=(z, y, x)).astype(np.float32)

    yy, xx = np.ogrid[:y, :x]
    center_left = (y // 2, x // 3)
    center_right = (y // 2, 2 * x // 3)
    r = 28

    mask2d = (
        ((yy - center_left[0]) ** 2 + (xx - center_left[1]) ** 2 <= r**2)
        | ((yy - center_right[0]) ** 2 + (xx - center_right[1]) ** 2 <= r**2)
    )

    mask_gt = np.repeat(mask2d[np.newaxis, :, :], z, axis=0).astype(np.uint8)

    meta = {"dummy": True, "spacing": [1.5, 1.5, 1.5]}
    spacing = (1.5, 1.5, 1.5)

    return CaseData(
        case_id=case_id,
        ct=ct,
        mask_gt=mask_gt,
        spacing=spacing,
        meta=meta,
    )