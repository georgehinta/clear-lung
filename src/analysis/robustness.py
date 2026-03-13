import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from typing import Dict, List, Callable
from src.metrics import SegmentationEvaluator

def add_gaussian_noise(image: np.ndarray, std: float, seed: int = 42) -> np.ndarray:
    """
    Add Gaussian noise to medical images (simplified version for testing)
    Simulates scanner noise in CT/MRI images
    
    """
    np.random.seed(seed)
    noise = np.random.normal(0, std, image.shape)
    noisy_img = np.clip(image + noise, 0, 255)
    return noisy_img

def analyze_robustness(
    images: List[np.ndarray],
    gt_masks: List[np.ndarray],
    seg_model: Callable,  # Segmentation model (input: image, output: mask)
    evaluator: SegmentationEvaluator,
    noise_levels: List[float] = [0.0, 5.0, 10.0, 15.0],
    case_ids: List[str] = None
) -> pd.DataFrame:
    """
    Analyze segmentation model robustness to Gaussian noise
    Computes Dice coefficient across different noise intensities
    
    """
    if case_ids is None:
        case_ids = [f"case_{i}" for i in range(len(images))]
    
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
    save_path: str = "./results/figures/dice_vs_noise.png",
    is_placeholder: bool = True
) -> None:
    """
    Plot Dice coefficient vs noise intensity
    Supports placeholder plot (early development) and real plot (full experiment)
    
    """
    # Create output directory if it doesn't exist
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