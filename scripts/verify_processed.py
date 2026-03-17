#!/usr/bin/env python3
"""Verify processed QIN cases in data/processed.

This script checks that each processed case contains:
  - ct.npy (3D int16 array)
  - mask.npy (3D uint8 array)
  - meta.json (with expected fields)

It also verifies:
  - ct and mask have the same shape
  - mask contains only values {0,1}
  - mask is non-empty (at least one positive voxel)

This is intended as a lightweight sanity check that the dataset is ready for
team members to use as a standard input format.

Usage:
  python scripts/verify_processed.py --processed-root data/processed
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def check_case(case_dir: Path) -> Tuple[bool, List[str]]:
    errs: List[str] = []

    ct_path = case_dir / "ct.npy"
    mask_path = case_dir / "mask.npy"
    meta_path = case_dir / "meta.json"

    if not ct_path.exists():
        errs.append("missing ct.npy")
    if not mask_path.exists():
        errs.append("missing mask.npy")
    if not meta_path.exists():
        errs.append("missing meta.json")

    if errs:
        return False, errs

    try:
        ct = np.load(ct_path)
    except Exception as e:
        return False, [f"failed to load ct.npy: {e}"]

    try:
        mask = np.load(mask_path)
    except Exception as e:
        return False, [f"failed to load mask.npy: {e}"]

    if ct.ndim != 3:
        errs.append(f"ct.npy must be 3D, got shape {ct.shape}")
    if mask.ndim != 3:
        errs.append(f"mask.npy must be 3D, got shape {mask.shape}")
    if ct.shape != mask.shape:
        errs.append(f"shape mismatch: ct {ct.shape} vs mask {mask.shape}")

    if mask.dtype != np.uint8:
        errs.append(f"mask.npy dtype should be uint8, got {mask.dtype}")

    if mask.size > 0:
        unique = np.unique(mask)
        allowed = {0, 1}
        if not set(unique).issubset(allowed):
            errs.append(f"mask contains values outside {{0,1}}: {unique}")
        if np.sum(mask) == 0:
            errs.append("mask is empty (no positive voxels)")

    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("shape") != list(ct.shape):
            errs.append(f"meta.shape mismatch: {meta.get('shape')} vs {list(ct.shape)}")
    except Exception as e:
        errs.append(f"failed to load/validate meta.json: {e}")

    return (len(errs) == 0), errs


def main(raw_args: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify processed QIN dataset output.")
    parser.add_argument(
        "--processed-root",
        type=str,
        default="data/processed",
        help="Path to processed dataset root",
    )

    args = parser.parse_args(raw_args)
    root = Path(args.processed_root)

    if not root.exists():
        print(f"[ERROR] processed_root does not exist: {root}")
        return 1

    case_dirs = sorted([p for p in root.iterdir() if p.is_dir()])

    if not case_dirs:
        print(f"[ERROR] No case directories found in: {root}")
        return 1

    all_ok = True
    for case_dir in case_dirs:
        ok, errs = check_case(case_dir)
        if ok:
            print(f"[OK] {case_dir.name}")
        else:
            all_ok = False
            print(f"[FAIL] {case_dir.name}")
            for e in errs:
                print(f"  - {e}")

    if all_ok:
        print(f"\nAll {len(case_dirs)} cases passed verification.")
        return 0

    print(f"\nVerification failed for {sum(1 for c in case_dirs if not check_case(c)[0])} cases.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
