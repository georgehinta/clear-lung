import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple


def statistical_summary(
    metrics_dict: Dict[str, List[float]],
    metrics_names: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Generate comprehensive statistical summary for multiple metrics.
    
    Calculates mean, std, min, max, median, 25th and 75th percentiles.
    
    Args:
        metrics_dict: Dictionary with metric names as keys and lists of values
        metrics_names: Optional list to specify order of metrics (default: all keys)
    
    Returns:
        DataFrame with statistical summary
    
    Examples:
        >>> metrics = {
        ...     "dice": [0.85, 0.90, 0.88],
        ...     "iou": [0.75, 0.82, 0.78]
        ... }
        >>> summary = statistical_summary(metrics)
    """
    if metrics_names is None:
        metrics_names = list(metrics_dict.keys())
    
    summary_stats = {}
    
    for metric_name in metrics_names:
        if metric_name not in metrics_dict:
            continue
        
        values = np.array(metrics_dict[metric_name])
        
        summary_stats[metric_name] = {
            "count": len(values),
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "median": float(np.median(values)),
            "q25": float(np.percentile(values, 25)),
            "q75": float(np.percentile(values, 75)),
        }
    
    return pd.DataFrame(summary_stats).T


def confidence_interval(
    values: np.ndarray,
    confidence: float = 0.95,
    method: str = "standard"
) -> Tuple[float, float]:
    """
    Calculate confidence interval for a metric.
    
    Args:
        values: Array of metric values
        confidence: Confidence level (default: 0.95 for 95% CI)
        method: Method for CI calculation
                - "standard": Using standard error
                - "bootstrap": Using bootstrap (requires more samples)
                - "percentile": Using percentile method
    
    Returns:
        Tuple of (lower_bound, upper_bound)
    
    Notes:
        - Standard error method assumes normal distribution
        - Bootstrap and percentile methods are more robust
        - For small samples (n < 30), consider using percentile method
    
    Examples:
        >>> dice_scores = np.array([0.85, 0.88, 0.90, 0.87])
        >>> lower, upper = confidence_interval(dice_scores, confidence=0.95)
    """
    values = np.array(values)
    n = len(values)
    
    if n == 0:
        raise ValueError("Empty input array")
    
    if method == "standard":
        # Standard error method
        mean = np.mean(values)
        stderr = np.std(values) / np.sqrt(n)
        
        # Critical value (approximate using normal distribution)
        # For 95% CI: z ≈ 1.96
        alpha = 1 - confidence
        z_critical = 1.96 if alpha == 0.05 else 2.576  # Approximate
        
        margin = z_critical * stderr
        return float(mean - margin), float(mean + margin)
    
    elif method == "percentile":
        # Percentile method (bootstrap)
        alpha = 1 - confidence
        lower_percentile = alpha / 2 * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        lower = np.percentile(values, lower_percentile)
        upper = np.percentile(values, upper_percentile)
        return float(lower), float(upper)
    
    elif method == "bootstrap":
        # Bootstrap method (requires more computation)
        n_bootstrap = 1000
        bootstrap_means = []
        
        np.random.seed(42)
        for _ in range(n_bootstrap):
            sample = np.random.choice(values, size=n, replace=True)
            bootstrap_means.append(np.mean(sample))
        
        alpha = 1 - confidence
        lower = np.percentile(bootstrap_means, alpha / 2 * 100)
        upper = np.percentile(bootstrap_means, (1 - alpha / 2) * 100)
        return float(lower), float(upper)
    
    else:
        raise ValueError(f"Unknown method: {method}")


def compute_outliers(
    values: np.ndarray,
    method: str = "iqr",
    threshold: float = 1.5
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detect outliers in metric values.
    
    Args:
        values: Array of metric values
        method: Detection method
                - "iqr": Interquartile range (default)
                - "zscore": Z-score method
                - "mad": Median Absolute Deviation
        threshold: Threshold for outlier detection
                  - IQR: multiply factor (default 1.5)
                  - Z-score: standard deviations (default 1.5 → ~7%)
                  - MAD: multiply factor (default 1.5)
    
    Returns:
        Tuple of (outlier_mask, outlier_values)
    
    Examples:
        >>> dice_scores = np.array([0.85, 0.88, 0.15, 0.87])  # 0.15 is outlier
        >>> outlier_mask, outliers = compute_outliers(dice_scores)
    """
    values = np.array(values)
    
    if method == "iqr":
        # Interquartile range method
        q1 = np.percentile(values, 25)
        q3 = np.percentile(values, 75)
        iqr = q3 - q1
        
        lower_bound = q1 - threshold * iqr
        upper_bound = q3 + threshold * iqr
        
        outlier_mask = (values < lower_bound) | (values > upper_bound)
    
    elif method == "zscore":
        # Z-score method
        z_scores = np.abs((values - np.mean(values)) / np.std(values))
        outlier_mask = z_scores > threshold
    
    elif method == "mad":
        # Median Absolute Deviation
        median = np.median(values)
        mad = np.median(np.abs(values - median))
        
        # Modified Z-score using MAD
        modified_z = 0.6745 * (values - median) / mad
        outlier_mask = np.abs(modified_z) > threshold
    
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return outlier_mask, values[outlier_mask]


def correlation_analysis(
    metrics_dict: Dict[str, List[float]],
    method: str = "pearson"
) -> pd.DataFrame:
    """
    Calculate correlation between different metrics.
    
    Args:
        metrics_dict: Dictionary with metric names and values
        method: Correlation method
                - "pearson": Pearson correlation (default)
                - "spearman": Spearman rank correlation
                - "kendall": Kendall tau correlation
    
    Returns:
        Correlation matrix as DataFrame
    
    Notes:
        - Pearson: assumes linear relationship, sensitive to outliers
        - Spearman: rank-based, robust to outliers
        - Kendall: rank-based, slower but more robust
    
    Examples:
        >>> metrics = {
        ...     "dice": [0.85, 0.90, 0.88],
        ...     "iou": [0.75, 0.82, 0.78]
        ... }
        >>> corr = correlation_analysis(metrics, method="spearman")
    """
    df = pd.DataFrame(metrics_dict)
    
    if method == "pearson":
        corr_matrix = df.corr(method="pearson")
    elif method == "spearman":
        corr_matrix = df.corr(method="spearman")
    elif method == "kendall":
        corr_matrix = df.corr(method="kendall")
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return corr_matrix


def distribution_analysis(
    values: np.ndarray,
    metric_name: str = "metric"
) -> Dict[str, float]:
    """
    Analyze distribution characteristics of metric values.
    
    Args:
        values: Array of metric values
        metric_name: Name of the metric (for output)
    
    Returns:
        Dictionary with distribution characteristics:
        - skewness: Distribution asymmetry (-∞ to +∞, 0 = symmetric)
        - kurtosis: Distribution tail weight (0 = normal)
        - cv: Coefficient of variation (std / mean)
        - range: Max - Min
        - iqr: Interquartile range (Q3 - Q1)
    
    Notes:
        - Skewness > 0: right-skewed (tail to right)
        - Skewness < 0: left-skewed (tail to left)
        - Kurtosis > 0: heavier tails than normal
        - Kurtosis < 0: lighter tails than normal
    
    Examples:
        >>> dice_scores = np.array([0.85, 0.88, 0.90, 0.87, 0.89])
        >>> dist_props = distribution_analysis(dice_scores, "dice")
    """
    from scipy import stats
    
    values = np.array(values)
    mean = np.mean(values)
    std = np.std(values)
    
    # Avoid division by zero
    if mean == 0:
        cv = np.inf
    else:
        cv = std / mean
    
    q1 = np.percentile(values, 25)
    q3 = np.percentile(values, 75)
    
    distribution_props = {
        f"{metric_name}_skewness": float(stats.skew(values)),
        f"{metric_name}_kurtosis": float(stats.kurtosis(values)),
        f"{metric_name}_coefficient_of_variation": float(cv),
        f"{metric_name}_range": float(np.max(values) - np.min(values)),
        f"{metric_name}_iqr": float(q3 - q1),
        f"{metric_name}_q1": float(q1),
        f"{metric_name}_q3": float(q3),
    }
    
    return distribution_props


def compare_methods(
    method1_results: Dict[str, List[float]],
    method2_results: Dict[str, List[float]],
    metric_name: str = "dice",
    alpha: float = 0.05
) -> Dict[str, float]:
    """
    Compare performance between two segmentation methods using statistical tests.
    
    Args:
        method1_results: Results from first method
        method2_results: Results from second method
        metric_name: Metric to compare (default: "dice")
        alpha: Significance level (default: 0.05)
    
    Returns:
        Dictionary with test statistics and p-values
    
    Notes:
        - Uses paired t-test (assumes paired samples)
        - Also performs Wilcoxon test (non-parametric alternative)
    
    Examples:
        >>> method1_dice = [0.85, 0.88, 0.90]
        >>> method2_dice = [0.82, 0.86, 0.91]
        >>> comparison = compare_methods(
        ...     {"dice": method1_dice},
        ...     {"dice": method2_dice}
        ... )
    """
    from scipy import stats
    
    if metric_name not in method1_results or metric_name not in method2_results:
        raise ValueError(f"Metric '{metric_name}' not found in one or both results")
    
    values1 = np.array(method1_results[metric_name])
    values2 = np.array(method2_results[metric_name])
    
    if len(values1) != len(values2):
        raise ValueError("Methods must have same number of samples for paired test")
    
    # Paired t-test
    t_stat, t_pval = stats.ttest_rel(values1, values2)
    
    # Wilcoxon signed-rank test (non-parametric)
    w_stat, w_pval = stats.wilcoxon(values1, values2)
    
    # Calculate effect size (Cohen's d for paired samples)
    diff = values1 - values2
    cohen_d = np.mean(diff) / np.std(diff)
    
    # Mean difference
    mean_diff = np.mean(diff)
    std_diff = np.std(diff)
    
    return {
        f"{metric_name}_mean_method1": float(np.mean(values1)),
        f"{metric_name}_mean_method2": float(np.mean(values2)),
        f"{metric_name}_mean_difference": float(mean_diff),
        f"{metric_name}_std_difference": float(std_diff),
        f"{metric_name}_t_statistic": float(t_stat),
        f"{metric_name}_t_pvalue": float(t_pval),
        f"{metric_name}_wilcoxon_statistic": float(w_stat),
        f"{metric_name}_wilcoxon_pvalue": float(w_pval),
        f"{metric_name}_cohens_d": float(cohen_d),
        f"{metric_name}_significant": bool(t_pval < alpha),
    }


def bland_altman_analysis(
    method1_results: np.ndarray,
    method2_results: np.ndarray
) -> Dict[str, float]:
    """
    Perform Bland-Altman analysis for comparing two methods.
    
    Bland-Altman plot shows agreement between two methods.
    
    Args:
        method1_results: Results from first method
        method2_results: Results from second method
    
    Returns:
        Dictionary with Bland-Altman statistics:
        - mean_diff: Average difference
        - std_diff: Standard deviation of differences
        - upper_loa: Upper limit of agreement (mean + 1.96*std)
        - lower_loa: Lower limit of agreement (mean - 1.96*std)
    
    Notes:
        - Useful for clinical applications
        - Assumes differences are normally distributed
        - LOA (Limits of Agreement) indicate expected range of differences
    """
    method1_results = np.array(method1_results)
    method2_results = np.array(method2_results)
    
    # Calculate differences and means
    differences = method1_results - method2_results
    means = (method1_results + method2_results) / 2.0
    
    mean_diff = np.mean(differences)
    std_diff = np.std(differences)
    
    # Calculate limits of agreement
    upper_loa = mean_diff + 1.96 * std_diff
    lower_loa = mean_diff - 1.96 * std_diff
    
    return {
        "mean_difference": float(mean_diff),
        "std_difference": float(std_diff),
        "upper_loa": float(upper_loa),
        "lower_loa": float(lower_loa),
        "loa_range": float(upper_loa - lower_loa),
    }

