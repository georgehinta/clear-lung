import numpy as np
from typing import Optional, Tuple


def volume_error(
    pred: np.ndarray,
    gt: np.ndarray,
    spacing: Tuple[float, float, float],
    threshold: float = 0.5
) -> float:
    """
    Calculate volume error as a percentage.
    
    Volume Error (%) = |V_pred - V_gt| / V_gt * 100
    
    Measures how accurately the predicted segmentation volume matches ground truth.
    
    Args:
        pred: Predicted segmentation (binary or continuous probability map)
        gt: Ground truth segmentation (binary)
        spacing: Voxel spacing (sx, sy, sz) in mm or appropriate unit
        threshold: Threshold for converting predictions to binary (default: 0.5)
    
    Returns:
        Volume error as percentage
    
    Raises:
        ValueError: If shapes don't match or spacing is invalid
        ZeroDivisionError: If ground truth volume is 0
    
    Notes:
        - For perfect segmentation: volume_error = 0%
        - Negative value means underestimation, positive means overestimation
        - Useful for organ/lesion volume quantification
    
    Examples:
        >>> pred = np.ones((10, 10, 10))
        >>> gt = np.ones((10, 10, 10))
        >>> spacing = (1.0, 1.0, 1.0)
        >>> volume_error(pred, gt, spacing)  # 0% (perfect)
    """
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")
    
    if len(spacing) != 3 or any(s <= 0 for s in spacing):
        raise ValueError(f"Invalid spacing: {spacing}. Must be 3 positive values.")
    
    # Convert to binary
    pred_bin = (pred > threshold).astype(np.bool_)
    gt_bin = (gt > 0).astype(np.bool_)
    
    # Calculate voxel volume
    voxel_volume = float(np.prod(spacing))
    
    # Calculate volumes
    pred_vol = pred_bin.sum() * voxel_volume
    gt_vol = gt_bin.sum() * voxel_volume
    
    if gt_vol == 0:
        # Ground truth is empty
        if pred_vol == 0:
            return 0.0  # Both empty: perfect
        else:
            return float('inf')  # Predicted something but GT is empty
    
    # Volume error formula
    vol_error_pct = abs(pred_vol - gt_vol) / gt_vol * 100.0
    
    return float(vol_error_pct)


def signed_volume_error(
    pred: np.ndarray,
    gt: np.ndarray,
    spacing: Tuple[float, float, float],
    threshold: float = 0.5
) -> float:
    """
    Calculate signed volume error (preserves direction of error).
    
    Signed Volume Error (%) = (V_pred - V_gt) / V_gt * 100
    
    Positive values indicate overestimation, negative values indicate underestimation.
    
    Args:
        pred: Predicted segmentation
        gt: Ground truth segmentation
        spacing: Voxel spacing
        threshold: Threshold for converting predictions to binary
    
    Returns:
        Signed volume error as percentage
    
    Notes:
        - Useful to see if model tends to over or underestimate volume
        - Sign indicates bias direction
    """
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")
    
    if len(spacing) != 3 or any(s <= 0 for s in spacing):
        raise ValueError(f"Invalid spacing: {spacing}")
    
    # Convert to binary
    pred_bin = (pred > threshold).astype(np.bool_)
    gt_bin = (gt > 0).astype(np.bool_)
    
    # Calculate volumes
    voxel_volume = float(np.prod(spacing))
    pred_vol = pred_bin.sum() * voxel_volume
    gt_vol = gt_bin.sum() * voxel_volume
    
    if gt_vol == 0:
        return 0.0 if pred_vol == 0 else float('inf')
    
    # Signed volume error
    signed_vol_error_pct = (pred_vol - gt_vol) / gt_vol * 100.0
    
    return float(signed_vol_error_pct)


def volume_diff_ml(
    pred: np.ndarray,
    gt: np.ndarray,
    spacing: Tuple[float, float, float],
    threshold: float = 0.5
) -> float:
    """
    Calculate absolute volume difference in mL (or appropriate unit).
    
    Args:
        pred: Predicted segmentation
        gt: Ground truth segmentation
        spacing: Voxel spacing in mm (converts to mL if spacing is in mm)
        threshold: Threshold for converting predictions to binary
    
    Returns:
        Absolute volume difference in mL
    
    Notes:
        - Assumes spacing is in millimeters (mm^3)
        - 1 mL = 1000 mm^3
    """
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")
    
    # Convert to binary
    pred_bin = (pred > threshold).astype(np.bool_)
    gt_bin = (gt > 0).astype(np.bool_)
    
    # Calculate volumes in mm^3
    voxel_volume = float(np.prod(spacing))  # mm^3
    pred_vol = pred_bin.sum() * voxel_volume
    gt_vol = gt_bin.sum() * voxel_volume
    
    # Convert to mL
    pred_vol_ml = pred_vol / 1000.0
    gt_vol_ml = gt_vol / 1000.0
    
    # Absolute difference
    vol_diff = abs(pred_vol_ml - gt_vol_ml)
    
    return float(vol_diff)


def hausdorff_distance(
    pred: np.ndarray,
    gt: np.ndarray,
    spacing: Tuple[float, float, float] = None,
    threshold: float = 0.5
) -> float:
    """
    Calculate Hausdorff distance between predicted and ground truth boundaries.
    
    Hausdorff Distance = max(d(pred, gt), d(gt, pred))
    
    Where d(A, B) = max_a min_b ||a - b||
    
    Measures maximum boundary distance between two segmentations.
    
    Args:
        pred: Predicted segmentation (binary or continuous)
        gt: Ground truth segmentation (binary)
        spacing: Optional voxel spacing for physical distance calculation
        threshold: Threshold for converting predictions to binary
    
    Returns:
        Hausdorff distance in voxel units (or mm if spacing provided)
    
    Notes:
        - Sensitive to outliers (single voxel errors affect result)
        - For robust boundary comparison, see 95% Hausdorff distance
        - Requires scipy.ndimage for efficient implementation
        - This is a simplified version; use scipy for production code
    
    Warning:
        This is a simplified implementation. For accurate results, use scipy:
        from scipy.spatial.distance import directed_hausdorff
    """
    try:
        from scipy.ndimage import distance_transform_edt
    except ImportError:
        raise ImportError("scipy required for Hausdorff distance calculation")
    
    # Convert to binary
    pred_bin = (pred > threshold).astype(np.bool_)
    gt_bin = (gt > 0).astype(np.bool_)
    
    # Handle empty cases
    if pred_bin.sum() == 0 or gt_bin.sum() == 0:
        return float('inf')
    
    # Calculate distance transforms
    pred_dist = distance_transform_edt(~pred_bin)
    gt_dist = distance_transform_edt(~gt_bin)
    
    # Get maximum distances (Hausdorff distance)
    # Forward direction: max distance from gt to pred
    forward = np.max(gt_dist[pred_bin])
    # Backward direction: max distance from pred to gt
    backward = np.max(pred_dist[gt_bin])
    
    # Hausdorff distance
    hd = max(forward, backward)
    
    # Scale by spacing if provided
    if spacing is not None:
        # Average spacing as scale factor
        avg_spacing = float(np.mean(spacing))
        hd = hd * avg_spacing
    
    return float(hd)


def median_hausdorff_distance(
    pred: np.ndarray,
    gt: np.ndarray,
    spacing: Tuple[float, float, float] = None,
    threshold: float = 0.5
) -> float:
    """
    Calculate median Hausdorff distance (more robust to outliers).
    
    Uses 50th percentile instead of maximum.
    
    Args:
        pred: Predicted segmentation
        gt: Ground truth segmentation
        spacing: Optional voxel spacing
        threshold: Threshold for converting predictions to binary
    
    Returns:
        Median Hausdorff distance
    
    Notes:
        - More robust than standard Hausdorff distance
        - Less sensitive to single outlier voxels
    """
    try:
        from scipy.ndimage import distance_transform_edt
    except ImportError:
        raise ImportError("scipy required for Hausdorff distance calculation")
    
    # Convert to binary
    pred_bin = (pred > threshold).astype(np.bool_)
    gt_bin = (gt > 0).astype(np.bool_)
    
    if pred_bin.sum() == 0 or gt_bin.sum() == 0:
        return float('inf')
    
    # Calculate distance transforms
    pred_dist = distance_transform_edt(~pred_bin)
    gt_dist = distance_transform_edt(~gt_bin)
    
    # Get median distances (50th percentile)
    forward = np.median(gt_dist[pred_bin])
    backward = np.median(pred_dist[gt_bin])
    
    # Median Hausdorff distance
    mhd = max(forward, backward)
    
    # Scale by spacing if provided
    if spacing is not None:
        avg_spacing = float(np.mean(spacing))
        mhd = mhd * avg_spacing
    
    return float(mhd)


def avg_surface_distance(
    pred: np.ndarray,
    gt: np.ndarray,
    spacing: Tuple[float, float, float] = None,
    threshold: float = 0.5
) -> float:
    """
    Calculate Average Surface Distance (ASD) between boundaries.
    
    ASD = (1/N_pred + 1/N_gt) * (sum_distances_pred + sum_distances_gt)
    
    Args:
        pred: Predicted segmentation
        gt: Ground truth segmentation
        spacing: Optional voxel spacing
        threshold: Threshold for converting predictions to binary
    
    Returns:
        Average surface distance
    
    Notes:
        - Symmetric metric (independent of order)
        - More robust than Hausdorff distance
        - Commonly used in medical image analysis
    """
    try:
        from scipy.ndimage import distance_transform_edt
    except ImportError:
        raise ImportError("scipy required for ASD calculation")
    
    # Convert to binary
    pred_bin = (pred > threshold).astype(np.bool_)
    gt_bin = (gt > 0).astype(np.bool_)
    
    if pred_bin.sum() == 0 or gt_bin.sum() == 0:
        return 0.0
    
    # Calculate distance transforms
    pred_dist = distance_transform_edt(~pred_bin)
    gt_dist = distance_transform_edt(~gt_bin)
    
    # Average distances
    dist_pred_to_gt = np.mean(gt_dist[pred_bin])
    dist_gt_to_pred = np.mean(pred_dist[gt_bin])
    
    # Average Surface Distance
    asd = (dist_pred_to_gt + dist_gt_to_pred) / 2.0
    
    # Scale by spacing if provided
    if spacing is not None:
        avg_spacing = float(np.mean(spacing))
        asd = asd * avg_spacing
    
    return float(asd)

