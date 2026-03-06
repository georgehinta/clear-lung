#!/usr/bin/env python3
"""
CLEAR-LUNG main experiment runner.

Pipeline (per case):
1) Load processed CT + GT mask (George: src/io)
2) Preprocess CT (Jacky: src/preprocess)
3) Apply noise (Mouryan: src/noise)
4) Segment lungs (Jay: src/segmentation)
5) Evaluate metrics + save results (Zhiyi: src/metrics + src/analysis)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml


# -----------------------------
# Utilities
# -----------------------------

def now_run_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def set_global_seed(seed: Optional[int]) -> None:
    if seed is None:
        return
    np.random.seed(seed)


# -----------------------------
# Data discovery
# -----------------------------

def discover_case_ids(processed_root: Path, limit: Optional[int] = None) -> List[str]:
    """
    Expects:
      data/processed/<case_id>/ct.nii.gz
      data/processed/<case_id>/mask.nii.gz
    """
    if not processed_root.exists():
        raise FileNotFoundError(f"Processed root not found: {processed_root}")

    case_ids: List[str] = []
    for child in sorted(processed_root.iterdir()):
        if not child.is_dir():
            continue
        ct_path = child / "ct.nii.gz"
        mask_path = child / "mask.nii.gz"
        if ct_path.exists() and mask_path.exists():
            case_ids.append(child.name)

    if limit is not None:
        case_ids = case_ids[: int(limit)]
    return case_ids


# -----------------------------
# Contracts (what your modules should provide)
# -----------------------------

@dataclass
class CaseData:
    case_id: str
    ct: np.ndarray                 # (Z,Y,X) float32
    mask_gt: np.ndarray            # (Z,Y,X) uint8/bool
    spacing: Tuple[float, float, float]  # (sz,sy,sx)
    meta: Dict[str, Any]


def _not_impl(name: str):
    raise NotImplementedError(
        f"{name} not implemented yet. "
        f"Implement the required function in the corresponding module."
    )


def load_processed_case(processed_root: Path, case_id: str) -> CaseData:
    """
    George should implement this in src/io.
    For now: tries to import src.io.qin_dataset.load_processed_case if it exists.
    """
    try:
        from src.io.qin_dataset import load_processed_case as impl  # type: ignore
        return impl(processed_root, case_id)
    except Exception as e:
        # If module missing or broken, fail loudly with guidance.
        raise RuntimeError(
            f"Failed to load processed case '{case_id}'. "
            f"Expected George to implement src/io/qin_dataset.py::load_processed_case.\n"
            f"Original error: {e}"
        )


def preprocess_volume(ct: np.ndarray, spacing: Tuple[float, float, float], cfg: Dict[str, Any]):
    """
    Jacky should implement this in src/preprocess/pipeline.py
    """
    try:
        from src.preprocess.pipeline import preprocess_volume as impl  # type: ignore
        return impl(ct, spacing, cfg)
    except Exception as e:
        raise RuntimeError(
            "Preprocessing not available. "
            "Expected Jacky to implement src/preprocess/pipeline.py::preprocess_volume.\n"
            f"Original error: {e}"
        )


def apply_noise(ct_pp: np.ndarray, cfg: Dict[str, Any]) -> np.ndarray:
    """
    Mouryan should implement this in src/noise/api.py
    """
    try:
        from src.noise.api import apply_noise as impl  # type: ignore
        return impl(ct_pp, cfg)
    except Exception as e:
        raise RuntimeError(
            "Noise injection not available. "
            "Expected Mouryan to implement src/noise/api.py::apply_noise.\n"
            f"Original error: {e}"
        )


def segment_lung(ct_in: np.ndarray, cfg: Dict[str, Any]) -> np.ndarray:
    """
    Jay should implement this in src/segmentation/api.py
    """
    try:
        from src.segmentation.api import segment_lung as impl  # type: ignore
        return impl(ct_in, cfg)
    except Exception as e:
        raise RuntimeError(
            "Segmentation not available. "
            "Expected Jay to implement src/segmentation/api.py::segment_lung.\n"
            f"Original error: {e}"
        )


def evaluate_metrics(mask_pred: np.ndarray, mask_gt: np.ndarray,
                     spacing: Tuple[float, float, float], cfg: Dict[str, Any]) -> Dict[str, float]:
    """
    Zhiyi should implement this in src/metrics/evaluator.py
    """
    try:
        from src.metrics.evaluator import evaluate as impl  # type: ignore
        return impl(mask_pred, mask_gt, spacing, cfg)
    except Exception as e:
        raise RuntimeError(
            "Metrics not available. "
            "Expected Zhiyi to implement src/metrics/evaluator.py::evaluate.\n"
            f"Original error: {e}"
        )


# -----------------------------
# Runner
# -----------------------------

def run_experiment(cfg: Dict[str, Any]) -> None:
    project_root = Path(cfg.get("project_root", ".")).resolve()

    processed_root = project_root / cfg.get("data", {}).get("processed_root", "data/processed")
    results_root = project_root / cfg.get("output", {}).get("results_root", "results")

    run_id = cfg.get("output", {}).get("run_id") or now_run_id()
    out_dir = results_root / run_id
    figs_dir = out_dir / "figures"
    tables_dir = out_dir / "tables"
    metrics_dir = out_dir / "metrics"

    for d in (out_dir, figs_dir, tables_dir, metrics_dir):
        ensure_dir(d)

    # Save config used
    with open(out_dir / "config_used.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    # Seed
    seed = cfg.get("seed", None)
    set_global_seed(seed)

    # Discover cases
    limit = cfg.get("data", {}).get("limit_cases", None)
    case_ids = discover_case_ids(processed_root, limit=limit)
    if not case_ids:
        raise RuntimeError(
            f"No processed cases found in {processed_root}. "
            "Expected data/processed/<case_id>/{ct.nii.gz,mask.nii.gz}"
        )

    print(f"[CLEAR-LUNG] run_id={run_id}")
    print(f"[CLEAR-LUNG] processed_root={processed_root}")
    print(f"[CLEAR-LUNG] cases={len(case_ids)} (limit={limit})")

    per_case_rows: List[Dict[str, Any]] = []

    # Noise settings: allow list of levels from config
    noise_cfg = cfg.get("noise", {})
    noise_levels = noise_cfg.get("levels", [None])  # e.g. [5, 15, 30]
    noise_type = noise_cfg.get("type", "gaussian")

    for case_id in case_ids:
        case = load_processed_case(processed_root, case_id)

        # Preprocess
        ct_pp, spacing_pp = preprocess_volume(case.ct, case.spacing, cfg.get("preprocess", {}))

        for level in noise_levels:
            # Apply noise
            noise_cfg_local = dict(noise_cfg)
            noise_cfg_local["type"] = noise_type
            noise_cfg_local["level"] = level
            ct_noisy = apply_noise(ct_pp, noise_cfg_local)

            # Segment
            mask_pred = segment_lung(ct_noisy, cfg.get("segmentation", {}))

            # Metrics
            m = evaluate_metrics(mask_pred, case.mask_gt, spacing_pp, cfg.get("metrics", {}))

            row = {
                "case_id": case_id,
                "noise_type": noise_type,
                "noise_level": level,
                **m,
            }
            per_case_rows.append(row)

            print(f"[CASE {case_id}] noise={noise_type}:{level} metrics={m}")

    # Write per-case metrics CSV
    csv_path = metrics_dir / "per_case_metrics.csv"
    fieldnames = sorted({k for r in per_case_rows for k in r.keys()})
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(per_case_rows)

    print(f"[CLEAR-LUNG] wrote: {csv_path}")

    # (Optional) summary + plots later (Zhiyi can implement in src/analysis)
    try:
        from src.analysis.robustness import summarize_and_save  # type: ignore
        summarize_and_save(per_case_rows, out_dir)
        print("[CLEAR-LUNG] summary + plots saved.")
    except Exception:
        # Totally fine for baseline skeleton.
        print("[CLEAR-LUNG] summarize_and_save not available yet (ok for baseline).")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CLEAR-LUNG experiment runner")
    p.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(Path(args.config))
    run_experiment(cfg)


if __name__ == "__main__":
    main()