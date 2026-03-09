# from __future__ import annotations

# from typing import Dict

# import numpy as np


# def apply_noise(ct_pp: np.ndarray, cfg: Dict) -> np.ndarray:
#     noise_type = cfg.get("type", "gaussian")
#     level = cfg.get("level", None)
#     seed = cfg.get("seed", None)

#     if seed is not None:
#         np.random.seed(seed)

#     ct_noisy = ct_pp.copy().astype(np.float32)

#     if level is None:
#         return ct_noisy

#     if noise_type == "gaussian":
#         noise = np.random.normal(loc=0.0, scale=float(level), size=ct_noisy.shape)
#         ct_noisy = ct_noisy + noise.astype(np.float32)

#     elif noise_type == "poisson":
#         shifted = ct_noisy - ct_noisy.min()
#         shifted = shifted / (shifted.max() + 1e-8)
#         scaled = shifted * max(float(level), 1.0)
#         noisy = np.random.poisson(scaled).astype(np.float32)
#         ct_noisy = noisy / max(float(level), 1.0)

#     return ct_noisy


#---------------updated code (added some helper functions and did some refinements)---------------
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np

from .gaussian import add_gaussian_noise
from .poisson import add_poisson_noise


def _make_rng(seed: Optional[int]) -> np.random.Generator:
    return np.random.default_rng(seed)


def apply_noise(ct_pp: np.ndarray, cfg: Dict) -> np.ndarray:
    """
    Unified noise API used by src/main.py.

    Expected cfg keys
    -----------------
    type: str
        "gaussian" or "poisson"
    level: float | int | None
        Noise level for one run (main.py sets this per loop)
    seed: int | None
        Random seed for deterministic output
    """
    noise_type = str(cfg.get("type", "gaussian")).lower()
    level = cfg.get("level", None)
    seed = cfg.get("seed", None)

    ct_noisy = ct_pp.astype(np.float32, copy=True)
    if level is None:
        return ct_noisy

    rng = _make_rng(seed)

    if noise_type == "gaussian":
        return add_gaussian_noise(ct_noisy, sigma=float(level), rng=rng)

    if noise_type == "poisson":
        return add_poisson_noise(ct_noisy, level=float(level), rng=rng)

    raise ValueError(f"Unsupported noise type: {noise_type}. Use 'gaussian' or 'poisson'.")


def save_noise_panel(
    ct_pp: np.ndarray,
    noise_type: str,
    levels: Iterable[float],
    seed: Optional[int],
    save_path: str | Path,
    slice_idx: Optional[int] = None,
    title: Optional[str] = None,
) -> None:
    """
    Save one figure panel showing original + multiple noisy versions on same slice.
    """
    import matplotlib.pyplot as plt

    if ct_pp.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {ct_pp.shape}")

    levels = list(levels)
    if len(levels) == 0:
        raise ValueError("levels must contain at least one noise level")

    z = ct_pp.shape[0] // 2 if slice_idx is None else int(slice_idx)
    z = max(0, min(z, ct_pp.shape[0] - 1))

    images = [("original", ct_pp[z])]
    for lvl in levels:
        noisy = apply_noise(
            ct_pp,
            {
                "type": noise_type,
                "level": float(lvl),
                "seed": seed,
            },
        )
        images.append((f"{noise_type}: {lvl}", noisy[z]))

    all_vals = np.concatenate([img.ravel() for _, img in images])
    vmin = float(np.percentile(all_vals, 1))
    vmax = float(np.percentile(all_vals, 99))

    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), constrained_layout=True)
    if n == 1:
        axes = [axes]

    for ax, (name, img) in zip(axes, images):
        ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(name)
        ax.axis("off")

    fig.suptitle(title or f"Noise panel ({noise_type}) - slice z={z}")

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)