from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np


def save_metric_curve(x: Iterable[float], y: Iterable[float], save_path: str | Path, title: str, xlabel: str, ylabel: str) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 5))
    plt.plot(list(x), list(y), marker="o")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_mid_slice(ct: np.ndarray, mask: Optional[np.ndarray], save_path: str | Path, title: str = "Mid slice") -> None:
    if ct.ndim != 3:
        raise ValueError("save_mid_slice expects a 3D volume")
    z = ct.shape[0] // 2
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 6))
    plt.imshow(ct[z], cmap="gray")
    if mask is not None:
        plt.contour(mask[z].astype(float), levels=[0.5])
    plt.axis("off")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
