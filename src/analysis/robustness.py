import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from typing import Dict, List, Callable, Optional, Tuple
from src.metrics.evaluator import SegmentationEvaluator


def add_gaussian_noise(
    image: np.ndarray,
    std: float,
    seed: int = 42,
    value_range: Optional[Tuple[float, float]] = None
) -> np.ndarray:
    """
    Add Gaussian noise to medical images.
    
    Simulates scanner noise in CT/MRI images while preserving value range.
    
    Args:
        image: Input medical image
        std: Standard deviation of Gaussian noise
        seed: Random seed for reproducibility
        value_range: Optional (min, max) for clipping. If None, uses image's actual range with 10% margin
    
    Returns:
        Noisy image with preserved value range
    """
    np.random.seed(seed)
    noise = np.random.normal(0, std, image.shape)
    noisy_img = image + noise
    
    # Determine clipping range
    if value_range is not None:
        vmin, vmax = value_range
    else:
        # Auto-detect range from image with margin
        vmin, vmax = image.min(), image.max()
        margin = (vmax - vmin) * 0.1
        vmax = vmax + margin
    
    noisy_img = np.clip(noisy_img, vmin, vmax)
    return noisy_img


def analyze_robustness(
    images: List[np.ndarray],
    gt_masks: List[np.ndarray],
    seg_model: Callable,
    evaluator: Optional[SegmentationEvaluator] = None,
    noise_levels: List[float] = None,
    case_ids: Optional[List[str]] = None,
    spacing: Optional[Tuple[float, float, float]] = None
) -> pd.DataFrame:
    """
    Analyze segmentation model robustness to Gaussian noise.
    
    Computes Dice coefficient across different noise intensities.
    
    Args:
        images: List of input medical images
        gt_masks: List of ground truth masks
        seg_model: Segmentation model function (input: image, output: binary mask)
        evaluator: Optional SegmentationEvaluator. If None, creates one with provided spacing
        noise_levels: List of noise standard deviations. Default: [0.0, 5.0, 10.0, 15.0]
        case_ids: Optional list of case identifiers. Default: "case_0", "case_1", ...
        spacing: Voxel spacing for evaluator initialization (only if evaluator is None)
    
    Returns:
        DataFrame with columns: noise_level, mean_dice, std_dice
    """
    if noise_levels is None:
        noise_levels = [0.0, 5.0, 10.0, 15.0]
    
    if case_ids is None:
        case_ids = [f"case_{i}" for i in range(len(images))]
    
    if evaluator is None:
        evaluator = SegmentationEvaluator(spacing=spacing)
    
    # Store Dice results for each noise level
    dice_results = []
    for level in noise_levels:
        # Add noise to all images
        noisy_images = [add_gaussian_noise(img, level) for img in images]
        
        # Run segmentation on noisy images
        pred_masks = [seg_model(img) for img in noisy_images]
        
        # Calculate metrics
        batch_metrics = evaluator.evaluate_batch(pred_masks, gt_masks, case_ids)
        
        # Record mean/std Dice for current noise level
        dice_results.append({
            "noise_level": level,
            "mean_dice": batch_metrics["summary"]["mean_dice"],
            "std_dice": batch_metrics["summary"]["std_dice"]
        })
    
    return pd.DataFrame(dice_results)


def plot_dice_vs_noise(
    dice_df: pd.DataFrame,
    save_path: Optional[str] = None,
    is_placeholder: bool = True
) -> None:
    """
    Plot Dice coefficient vs noise intensity.
    
    Supports placeholder plot (early development) and real plot (full experiment).
    
    Args:
        dice_df: DataFrame with columns: noise_level, mean_dice, std_dice
        save_path: Path to save figure. If None, saves to ./results/figures/dice_vs_noise.png
        is_placeholder: If True, creates empty placeholder. If False, plots actual data.
    """
    # Determine save path
    if save_path is None:
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        save_path = os.path.join(project_root, "results", "figures", "dice_vs_noise.png")
    
    # Create output directory if needed
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Create plot
    plt.figure(figsize=(8, 6))
    if is_placeholder:
        # Placeholder plot (for early deliverables)
        plt.plot([], [], 'b-', label="Dice vs Noise (Placeholder)")
        plt.xlabel("Noise Level (Gaussian Std)")
        plt.ylabel("Mean Dice Coefficient")
        plt.title("Dice vs Noise Intensity (Placeholder)")
        plt.legend()
    else:
        # Real plot with error bars (mean ± std)
        plt.errorbar(
            dice_df["noise_level"],
            dice_df["mean_dice"],
            yerr=dice_df["std_dice"],
            fmt='o-', color='b', capsize=5, label="Mean ± Std Dice"
        )
        plt.xlabel("Noise Level (Gaussian Std)")
        plt.ylabel("Mean Dice Coefficient")
        plt.title("Dice vs Noise Intensity")
        plt.grid(alpha=0.3)
        plt.legend()
    
    # Save plot
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Plot saved to: {save_path}")
