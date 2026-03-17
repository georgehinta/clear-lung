"""
This module provides comprehensive analysis capabilities:

- Robustness Analysis:
  - Add Gaussian noise to images
  - Evaluate model performance under noise
  - Plot robustness curves

- Statistical Analysis:
  - Distribution analysis
  - Confidence intervals
  - Statistical tests
  - Correlation analysis
  - Outlier detection

Usage:
    >>> from src.analysis import analyze_robustness, statistical_summary
    >>> robustness_df = analyze_robustness(images, masks, model, evaluator)
    >>> stats = statistical_summary(metrics_dict)
"""

from .robustness import (
    add_gaussian_noise,
    analyze_robustness,
    plot_dice_vs_noise,
)

from .statistics import (
    statistical_summary,
    confidence_interval,
    compute_outliers,
    correlation_analysis,
    distribution_analysis,
)

__all__ = [
    # Robustness analysis
    "add_gaussian_noise",
    "analyze_robustness",
    "plot_dice_vs_noise",
    # Statistical analysis
    "statistical_summary",
    "confidence_interval",
    "compute_outliers",
    "correlation_analysis",
    "distribution_analysis",
]
