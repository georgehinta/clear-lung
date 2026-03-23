import numpy as np
from typing import Optional


def dice(
    pred: np.ndarray,
    gt: np.ndarray,
    threshold: float = 0.5,
    smooth: float = 1e-6
) -> float:
    """
    Calculate Dice coefficient (F1 score).
    
    Dice = 2 * |X ∩ Y| / (|X| + |Y|)
    
    Also known as F1 score or Sørensen-Dice index.
    
    Args:
        pred: Predicted segmentation (can be binary or continuous probability map)
        gt: Ground truth segmentation (binary)
        threshold: Threshold for converting predictions to binary (default: 0.5)
        smooth: Small epsilon for numerical stability (default: 1e-6)
    
    Returns:
        Dice coefficient in range [0, 1] where 1 is perfect overlap
    
    Raises:
        ValueError: If inputs have different shapes
    
    Examples:
        >>> pred = np.array([[[1, 0], [0, 1]]])
        >>> gt = np.array([[[1, 1], [0, 0]]])
        >>> dice(pred, gt)  # Should be 0.5
    """
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")
    
    # Convert to binary
    pred_bin = (pred > threshold).astype(np.bool_)
    gt_bin = (gt > 0).astype(np.bool_)
    
    # Calculate intersection and union
    intersection = np.logical_and(pred_bin, gt_bin).sum()
    
    # Dice formula
    dice_val = 2.0 * intersection / (pred_bin.sum() + gt_bin.sum() + smooth)
    
    return float(dice_val)


def dice_per_class(
    pred: np.ndarray,
    gt: np.ndarray,
    num_classes: int,
    threshold: float = 0.5,
    smooth: float = 1e-6,
    ignore_index: Optional[int] = None
) -> np.ndarray:
    """
    Calculate Dice coefficient per class (for multi-class segmentation).
    
    Args:
        pred: Predicted segmentation with shape (..., num_classes) or (...) with class indices
        gt: Ground truth segmentation with shape (...) containing class indices
        num_classes: Number of classes
        threshold: Threshold for converting predictions to binary
        smooth: Epsilon for numerical stability
        ignore_index: Class index to ignore (e.g., background or unlabeled)
    
    Returns:
        Array of Dice coefficients, one per class
    
    Examples:
        >>> pred = np.array([[0, 1], [1, 0]])  # Binary predictions
        >>> gt = np.array([[0, 1], [1, 0]])
        >>> dice_per_class(pred, gt, 2)  # Should be [1.0, 1.0]
    """
    dice_scores = np.zeros(num_classes)
    
    for class_idx in range(num_classes):
        if ignore_index is not None and class_idx == ignore_index:
            dice_scores[class_idx] = np.nan
            continue
        
        # Extract binary masks for this class
        pred_class = (pred == class_idx).astype(np.bool_)
        gt_class = (gt == class_idx).astype(np.bool_)
        
        # Calculate Dice
        intersection = np.logical_and(pred_class, gt_class).sum()
        dice_val = 2.0 * intersection / (pred_class.sum() + gt_class.sum() + smooth)
        dice_scores[class_idx] = dice_val
    
    return dice_scores


def mean_dice(
    pred: np.ndarray,
    gt: np.ndarray,
    num_classes: int,
    threshold: float = 0.5,
    smooth: float = 1e-6,
    ignore_index: Optional[int] = None
) -> float:
    """
    Calculate mean Dice across all classes.
    
    Args:
        pred: Predicted segmentation
        gt: Ground truth segmentation
        num_classes: Number of classes
        threshold: Threshold for converting predictions to binary
        smooth: Epsilon for numerical stability
        ignore_index: Class index to ignore
    
    Returns:
        Mean Dice coefficient
    """
    dice_scores = dice_per_class(pred, gt, num_classes, threshold, smooth, ignore_index)
    
    # Ignore NaN values (from ignore_index)
    valid_scores = dice_scores[~np.isnan(dice_scores)]
    
    if len(valid_scores) == 0:
        return 0.0
    
    return float(np.mean(valid_scores))
