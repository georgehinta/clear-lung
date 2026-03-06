from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List


def summarize_and_save(per_case_rows: List[Dict[str, Any]], out_dir: Path) -> None:
    if not per_case_rows:
        return

    metrics = ["dice", "iou", "precision", "recall", "volume_error"]
    summary = {}

    for metric in metrics:
        vals = [float(r[metric]) for r in per_case_rows if metric in r]
        if vals:
            summary[metric] = sum(vals) / len(vals)

    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    summary_path = tables_dir / "summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "mean"])
        for k, v in summary.items():
            writer.writerow([k, v])