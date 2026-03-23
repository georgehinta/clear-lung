import numpy as np
from typing import Optional


def iou(
    pred: np.ndarray,
    gt: np.ndarray,
    threshold: float = 0.5,
    smooth: float = 1e-6
) -> float:
    """
    Calculate Intersection over Union (IoU), also known as Jaccard index.
    
    IoU = |X ∩ Y| / |X ∪ Y|
    
    Args:
        pred: Predicted segmentation (can be binary or continuous probability map)
        gt: Ground truth segmentation (binary)
        threshold: Threshold for converting predictions to binary (default: 0.5)
        smooth: Small epsilon for numerical stability (default: 1e-6)
    
    Returns:
        IoU coefficient in range [0, 1] where 1 is perfect overlap
    
    Raises:
        ValueError: If inputs have different shapes
    
    Notes:
        - IoU is stricter than Dice: IoU ≤ Dice always
        - IoU = 0 iff there is no overlap
        - Used as main metric in many segmentation challenges (e.g., COCO)
    
    Examples:
        >>> pred = np.array([[[1, 0], [0, 1]]])
        >>> gt = np.array([[[1, 1], [0, 0]]])
        >>> iou(pred, gt)  # Should be 1/3 ≈ 0.333
    """
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")
    
    # Convert to binary
    pred_bin = (pred > threshold).astype(np.bool_)
    gt_bin = (gt > 0).astype(np.bool_)
    
    # Calculate intersection and union
    intersection = np.logical_and(pred_bin, gt_bin).sum()
    union = np.logical_or(pred_bin, gt_bin).sum()
    
    # IoU formula
    iou_val = intersection / (union + smooth)
    
    return float(iou_val)


def iou_per_class(
    pred: np.ndarray,
    gt: np.ndarray,
    num_classes: int,
    threshold: float = 0.5,
    smooth: float = 1e-6,
    ignore_index: Optional[int] = None
) -> np.ndarray:
    """
    Calculate IoU per class (for multi-class segmentation).
    
    Args:
        pred: Predicted segmentation with shape (...) containing class indices
        gt: Ground truth segmentation with shape (...) containing class indices
        num_classes: Number of classes
        threshold: Threshold for converting predictions to binary
        smooth: Epsilon for numerical stability
        ignore_index: Class index to ignore (e.g., background or unlabeled)
    
    Returns:
        Array of IoU scores, one per class
    
    Notes:
        - Often called per-class Jaccard
        - Background (class 0) is typically NOT ignored unless specified
    """
    iou_scores = np.zeros(num_classes)
    
    for class_idx in range(num_classes):
        if ignore_index is not None and class_idx == ignore_index:
            iou_scores[class_idx] = np.nan
            continue
        
        # Extract binary masks for this class
        pred_class = (pred == class_idx).astype(np.bool_)
        gt_class = (gt == class_idx).astype(np.bool_)
        
        # Calculate IoU
        intersection = np.logical_and(pred_class, gt_class).sum()
        union = np.logical_or(pred_class, gt_class).sum()
        iou_val = intersection / (union + smooth)
        
        iou_scores[class_idx] = iou_val
    
    return iou_scores


def mean_iou(
    pred: np.ndarray,
    gt: np.ndarray,
    num_classes: int,
    threshold: float = 0.5,
    smooth: float = 1e-6,
    ignore_index: Optional[int] = None
) -> float:
    """
    Calculate mean IoU across all classes (mIoU).
    
    Standard metric for semantic segmentation evaluation.
    
    Args:
        pred: Predicted segmentation
        gt: Ground truth segmentation
        num_classes: Number of classes
        threshold: Threshold for converting predictions to binary
        smooth: Epsilon for numerical stability
        ignore_index: Class index to ignore
    
    Returns:
        Mean IoU (mIoU) coefficient
    
    Notes:
        - This is the primary metric for many segmentation benchmarks
        - Often reported as percentage (mIoU * 100)
    """
    iou_scores = iou_per_class(pred, gt, num_classes, threshold, smooth, ignore_index)
    
    # Ignore NaN values (from ignore_index)
    valid_scores = iou_scores[~np.isnan(iou_scores)]
    
    if len(valid_scores) == 0:
        return 0.0
    
    return float(np.mean(valid_scores))


def frequency_weighted_iou(
    pred: np.ndarray,
    gt: np.ndarray,
    num_classes: int,
    threshold: float = 0.5,
    smooth: float = 1e-6,
    ignore_index: Optional[int] = None
) -> float:
    """
    Calculate frequency weighted IoU (FwIoU).
    
    Weights each class IoU by its frequency in the ground truth.
    Useful when classes are imbalanced.
    
    FwIoU = Σ(freq_i * IoU_i) / Σ(freq_i)
    
    Args:
        pred: Predicted segmentation
        gt: Ground truth segmentation
        num_classes: Number of classes
        threshold: Threshold for converting predictions to binary
        smooth: Epsilon for numerical stability
        ignore_index: Class index to ignore
    
    Returns:
        Frequency weighted IoU
    
    Notes:
        - Biased toward common classes
        - Can be misleading for imbalanced datasets
        - Use with caution
    """
    iou_scores = iou_per_class(pred, gt, num_classes, threshold, smooth, ignore_index)
    
    # Calculate class frequencies
    gt_flat = gt.flatten()
    frequencies = np.bincount(gt_flat, minlength=num_classes) / len(gt_flat)
    
    # Handle ignored classes
    if ignore_index is not None:
        frequencies[ignore_index] = 0
        iou_scores[ignore_index] = 0
    
    # Weighted mean
    fwiou = np.sum(frequencies * iou_scores) / (np.sum(frequencies) + 1e-6)
    
    return float(fwiou)
