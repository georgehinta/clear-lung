"""
Segmentation package for CLEAR-LUNG.
"""

from .api import (
    segment_lung,
    get_default_config,
    save_overlay_figure,
    save_multi_slice_overlay,
)
from .threshold import threshold_segment
from .region_grow import region_grow_segment

__all__ = [
    "segment_lung",
    "get_default_config",
    "save_overlay_figure",
    "save_multi_slice_overlay",
    "threshold_segment",
    "region_grow_segment",
]