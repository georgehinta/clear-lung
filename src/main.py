#!/usr/bin/env python3
"""
CLEAR-LUNG main experiment runner.

Pipeline (per case):
1) Load processed CT + GT mask (George: src/io)
2) Preprocess CT (Jacky: src/preprocess)
3) Apply noise (Mouryan: src/noise)
4) Segment lungs (Jay: src/segment or src/segmentation)
5) Evaluate metrics + save results (Zhiyi: src/metrics + src/analysis)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

# Ensure project root is on sys.path so this script can be run from anywhere (e.g.
# when the workspace root isn't the project root).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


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
# Dataset loading
# -----------------------------

def load_dataset(
    processed_root: Path,
    limit: Optional[int] = None,
    one_per_patient: bool = False,
):
    """
    Load processed dataset using George's QINDataset loader.

    Expected processed structure:
      data/processed/<case_id>/
          ct.npy
          mask.npy
          meta.json
    """
    try:
        from src.io.qin_dataset import QINDataset  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "Failed to import QINDataset from src/io/qin_dataset.py.\n"
            f"Original error: {e}"
        )

    try:
        return QINDataset(
            processed_root=processed_root,
            limit=limit,
            one_per_patient=one_per_patient,
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed to initialize QINDataset with processed_root={processed_root}\n"
            f"Original error: {e}"
        )


# -----------------------------
# Module contracts
# -----------------------------

def preprocess_volume(
    ct: np.ndarray,
    spacing: Tuple[float, float, float],
    cfg: Dict[str, Any],
):
    """
    Jacky should implement this in src/preprocess/pipeline.py
    Expected return:
      ct_pp, spacing_pp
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
    Mouryan may implement this in one of:
      - src/noise/api.py
      - src/noise/injector.py
    """
    # First try src.noise.api
    try:
        from src.noise.api import apply_noise as impl  # type: ignore
        return impl(ct_pp, cfg)
    except Exception:
        pass

    # Fallback to injector pattern
    try:
        from src.noise.injector import apply_noise as impl  # type: ignore
        return impl(ct_pp, cfg)
    except Exception as e:
        raise RuntimeError(
            "Noise injection not available. "
            "Expected Mouryan to implement either:\n"
            "  - src/noise/api.py::apply_noise\n"
            "  - src/noise/injector.py::apply_noise\n"
            f"Original error: {e}"
        )


def segment_lung(ct_in: np.ndarray, cfg: Dict[str, Any]) -> np.ndarray:
    """
    Jay may implement this in one of:
      - src/segmentation/api.py
      - src/segment/factory.py
      - src/segment/<method>.py
    """
    # First try src.segmentation.api
    try:
        from src.segmentation.api import segment_lung as impl  # type: ignore
        return impl(ct_in, cfg)
    except Exception:
        pass

    # Fallback to src.segment.factory
    try:
        from src.segment.factory import get_segmenter  # type: ignore

        method = cfg.get("method", "otsu")
        segmenter = get_segmenter(method, cfg)
        return segmenter.segment(ct_in)
    except Exception:
        pass

    # Fallback to src.segment.factory.create_segmenter
    try:
        from src.segment.factory import create_segmenter  # type: ignore

        method = cfg.get("method", "otsu")
        segmenter = create_segmenter(method, cfg)
        return segmenter.segment(ct_in)
    except Exception as e:
        raise RuntimeError(
            "Segmentation not available. "
            "Expected Jay to implement one of:\n"
            "  - src/segmentation/api.py::segment_lung\n"
            "  - src/segment/factory.py::get_segmenter\n"
            "  - src/segment/factory.py::create_segmenter\n"
            f"Original error: {e}"
        )


def evaluate_metrics(
    mask_pred: np.ndarray,
    mask_gt: np.ndarray,
    spacing: Tuple[float, float, float],
    cfg: Dict[str, Any],
) -> Dict[str, float]:
    """
    Zhiyi should implement this in src/metrics/evaluator.py
    Expected:
      evaluate(mask_pred, mask_gt, spacing, cfg) -> dict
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

    data_cfg = cfg.get("data", {})
    output_cfg = cfg.get("output", {})
    preprocess_cfg = cfg.get("preprocess", {})
    noise_cfg = cfg.get("noise", {})
    segmentation_cfg = cfg.get("segmentation", {})
    metrics_cfg = cfg.get("metrics", {})

    processed_root = project_root / data_cfg.get("processed_root", "data/processed")
    results_root = project_root / output_cfg.get("results_root", "results")

    run_id = output_cfg.get("run_id") or now_run_id()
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
    set_global_seed(cfg.get("seed", None))

    # Load dataset
    limit = data_cfg.get("limit", data_cfg.get("limit_cases", None))
    one_per_patient = data_cfg.get("one_per_patient", False)
    dataset = load_dataset(processed_root=processed_root, limit=limit, one_per_patient=one_per_patient)

    print(f"[CLEAR-LUNG] run_id={run_id}")
    print(f"[CLEAR-LUNG] processed_root={processed_root}")
    print(f"[CLEAR-LUNG] cases={len(dataset)} (limit={limit})")

    per_case_rows: List[Dict[str, Any]] = []

    noise_levels = noise_cfg.get("levels", [None])
    noise_type = noise_cfg.get("type", "gaussian")

    for case in dataset:
        case_id = case.case_id

        # Preprocess
        ct_pp, spacing_pp = preprocess_volume(case.ct, case.spacing, preprocess_cfg)

        # Resample ground-truth mask to match any CT preprocessing changes
        # (e.g. spacing resampling / resizing) so metrics can be computed.
        if case.mask_gt.shape != ct_pp.shape:
            try:
                from scipy.ndimage import zoom

                zoom_factors = np.array(ct_pp.shape) / np.array(case.mask_gt.shape)
                mask_gt = zoom(case.mask_gt.astype(np.uint8), zoom_factors, order=0, mode="nearest")
            except Exception as e:
                raise RuntimeError(
                    "Failed to resample ground truth mask to match preprocessed CT shape. "
                    f"Original error: {e}"
                )
        else:
            mask_gt = case.mask_gt

        # -------------Optional noise panel for this case (same slice across levels)-------------
        if cfg.get("noise", {}).get("save_panel", False):
            try:
                from src.noise.api import save_noise_panel  # type: ignore
                panel_name = f"noise_panel_{case_id}.png"
                save_noise_panel(
                    ct_pp=ct_pp,
                    noise_type=noise_type,
                    levels=noise_levels,
                    seed=noise_cfg.get("seed", None),
                    save_path=figs_dir / panel_name,
                    slice_idx=cfg.get("noise", {}).get("panel_slice_idx", None),
                    title=f"Noise Levels - {case_id}",
                )
            except Exception as e:
                print(f"[CLEAR-LUNG] noise panel save failed for {case_id}: {e}")


        for level in noise_levels:
            # Apply noise
            noise_cfg_local = dict(noise_cfg)
            noise_cfg_local["type"] = noise_type
            noise_cfg_local["level"] = level
            ct_noisy = apply_noise(ct_pp, noise_cfg_local)

            # Segment
            if segmentation_cfg.get("method") == "oracle":
                # Oracle baseline: use the preprocessed/resampled ground-truth mask
                mask_pred = mask_gt.copy()
            else:
                mask_pred = segment_lung(ct_noisy, segmentation_cfg)

            # Metrics
            m = evaluate_metrics(mask_pred, mask_gt, spacing_pp, metrics_cfg)

            row = {
                "case_id": case_id,
                "noise_type": noise_type,
                "noise_level": level,
                **m,
            }
            per_case_rows.append(row)

            print(f"[CASE {case_id}] noise={noise_type}:{level} metrics={m}")

    if not per_case_rows:
        raise RuntimeError("No per-case results were generated.")

    # Write per-case metrics CSV
    csv_path = metrics_dir / "per_case_metrics.csv"
    fieldnames = sorted({k for r in per_case_rows for k in r.keys()})
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_case_rows)

    print(f"[CLEAR-LUNG] wrote: {csv_path}")

    # Optional summary / plots
    try:
        from src.analysis.robustness import summarize_and_save  # type: ignore
        summarize_and_save(per_case_rows, out_dir)
        print("[CLEAR-LUNG] summary + plots saved.")
    except Exception:
        print("[CLEAR-LUNG] summarize_and_save not available yet (ok for baseline).")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CLEAR-LUNG experiment runner")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(Path(args.config))
    run_experiment(cfg)


if __name__ == "__main__":
    main()