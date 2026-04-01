from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.metrics.evaluator import SegmentationEvaluator


def add_gaussian_noise(
    image: np.ndarray,
    std: float,
    seed: int = 42,
    value_range: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Add Gaussian noise to an image with deterministic seeding."""
    rng = np.random.default_rng(seed)
    noisy_img = image.astype(np.float32, copy=True) + rng.normal(0.0, std, image.shape).astype(np.float32)

    if value_range is not None:
        vmin, vmax = value_range
    else:
        vmin, vmax = float(image.min()), float(image.max())
        margin = (vmax - vmin) * 0.1
        vmin -= margin
        vmax += margin

    return np.clip(noisy_img, vmin, vmax)


def analyze_robustness(
    images: List[np.ndarray],
    gt_masks: List[np.ndarray],
    seg_model: Callable,
    evaluator: Optional[SegmentationEvaluator] = None,
    noise_levels: Optional[List[float]] = None,
    case_ids: Optional[List[str]] = None,
    spacing: Optional[Tuple[float, float, float]] = None,
) -> pd.DataFrame:
    """Evaluate robustness over multiple Gaussian noise levels."""
    if noise_levels is None:
        noise_levels = [0.0, 5.0, 10.0, 15.0]
    if case_ids is None:
        case_ids = [f"case_{i}" for i in range(len(images))]
    if evaluator is None:
        evaluator = SegmentationEvaluator(spacing=spacing)

    dice_results = []
    for level in noise_levels:
        noisy_images = [add_gaussian_noise(img, level) for img in images]
        pred_masks = [seg_model(img) for img in noisy_images]
        batch_metrics = evaluator.evaluate_batch(pred_masks, gt_masks, case_ids)
        dice_results.append(
            {
                "noise_level": level,
                "mean_dice": float(batch_metrics["summary"].get("mean_dice", np.nan)),
                "std_dice": float(batch_metrics["summary"].get("std_dice", np.nan)),
            }
        )

    return pd.DataFrame(dice_results)


def plot_dice_vs_noise(dice_df: pd.DataFrame, save_path: str | Path, is_placeholder: bool = False) -> None:
    """Save a Dice-vs-noise plot."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))
    if is_placeholder or dice_df.empty:
        plt.plot([], [], label="Dice vs Noise")
        plt.title("Dice vs Noise Intensity")
    else:
        plt.errorbar(
            dice_df["noise_level"],
            dice_df["mean_dice"],
            yerr=dice_df.get("std_dice"),
            fmt="o-",
            capsize=5,
            label="Mean ± Std Dice",
        )
        plt.grid(alpha=0.3)
        plt.legend()
        plt.title("Dice vs Noise Intensity")

    plt.xlabel("Noise Level")
    plt.ylabel("Dice Coefficient")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def summarize_results(rows: List[Dict]) -> pd.DataFrame:
    """Aggregate per-case rows by noise level and compute summary statistics."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    numeric_cols = [c for c in df.columns if c not in {"case_id", "noise_type"}]
    metric_cols = [c for c in numeric_cols if c != "noise_level"]

    grouped = df.groupby(["noise_type", "noise_level"], dropna=False)
    summary = grouped[metric_cols].agg(["mean", "std", "min", "max"]) if metric_cols else grouped.size().to_frame("count")
    summary.columns = ["_".join([p for p in col if p]).strip("_") for col in summary.columns.to_flat_index()]
    summary = summary.reset_index()
    summary.insert(0, "n_cases", grouped.size().values)
    return summary


def summarize_and_save(rows: List[Dict], out_dir: str | Path) -> pd.DataFrame:
    """Write summary CSV/JSON and a Dice-vs-noise figure for main.py."""
    out_dir = Path(out_dir)
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.DataFrame(rows)
    summary_df = summarize_results(rows)

    raw_df.to_csv(tables_dir / "per_case_metrics_copy.csv", index=False)
    summary_df.to_csv(tables_dir / "summary_by_noise.csv", index=False)

    json_payload = {
        "num_rows": int(len(raw_df)),
        "noise_types": sorted(raw_df["noise_type"].dropna().astype(str).unique().tolist()) if not raw_df.empty and "noise_type" in raw_df else [],
        "summary": summary_df.to_dict(orient="records"),
    }
    import json

    (tables_dir / "summary_by_noise.json").write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    if not summary_df.empty and "mean_dice_mean" in summary_df.columns:
        dice_plot_df = summary_df[["noise_level", "mean_dice_mean"]].copy()
        dice_plot_df = dice_plot_df.rename(columns={"mean_dice_mean": "mean_dice"})
        if "dice_std_mean" in summary_df.columns:
            dice_plot_df["std_dice"] = summary_df["dice_std_mean"]
        elif "dice_mean_std" in summary_df.columns:
            dice_plot_df["std_dice"] = summary_df["dice_mean_std"]
        else:
            dice_plot_df["std_dice"] = 0.0
        plot_dice_vs_noise(dice_plot_df, figures_dir / "dice_vs_noise.png")

    return summary_df
