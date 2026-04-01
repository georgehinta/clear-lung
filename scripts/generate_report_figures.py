#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.analysis.robustness import plot_dice_vs_noise


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate report figures from experiment outputs.")
    parser.add_argument("--results-dir", type=str, required=True, help="Path to one run directory under results/")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    summary_csv = results_dir / "tables" / "summary_by_noise.csv"
    if not summary_csv.exists():
        raise SystemExit(f"Missing summary file: {summary_csv}")

    df = pd.read_csv(summary_csv)
    if "mean_dice_mean" in df.columns:
        plot_df = df[["noise_level", "mean_dice_mean"]].rename(columns={"mean_dice_mean": "mean_dice"}).copy()
    elif "dice_mean" in df.columns:
        plot_df = df[["noise_level", "dice_mean"]].rename(columns={"dice_mean": "mean_dice"}).copy()
    else:
        raise SystemExit("Could not find a mean dice column in summary_by_noise.csv")

    if "dice_std" in df.columns:
        plot_df["std_dice"] = df["dice_std"]
    elif "dice_mean_std" in df.columns:
        plot_df["std_dice"] = df["dice_mean_std"]
    else:
        plot_df["std_dice"] = 0.0

    out_path = results_dir / "figures" / "dice_vs_noise_regenerated.png"
    plot_dice_vs_noise(plot_df, out_path)
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
