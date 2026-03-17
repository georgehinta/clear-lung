#!/usr/bin/env python3

import numpy as np
import sys
from pathlib import Path

# Ensure project root is on sys.path so 'src' can be imported when this script is run
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.segmentation.threshold import threshold_segment

case_dir = Path("data/processed/case_001")
ct = np.load(case_dir / "ct.npy")
mask_gt = np.load(case_dir / "mask.npy")

cfg = {"use_otsu": True, "min_size": 1000}

print('ct mean', float(ct.mean()), 'ct std', float(ct.std()))
try:
    from skimage.filters import threshold_otsu

    thresh = threshold_otsu(ct)
    print('otsu', float(thresh))
except Exception as e:
    print('otsu failed', e)

mask_pred = threshold_segment(ct, cfg)

inter = np.logical_and(mask_pred, mask_gt).sum()
union = np.logical_or(mask_pred, mask_gt).sum()

def bbox(mask):
    nz = np.nonzero(mask)
    if len(nz[0]) == 0:
        return None
    return (min(nz[0]), max(nz[0]), min(nz[1]), max(nz[1]), min(nz[2]), max(nz[2]))

print("pred sum", mask_pred.sum(), "gt sum", mask_gt.sum())
print("intersection", inter, "union", union)
print("dice", 2 * inter / (mask_pred.sum() + mask_gt.sum()) if (mask_pred.sum() + mask_gt.sum()) > 0 else 0)
print("iou", inter / union if union > 0 else 0)
pred_bbox = bbox(mask_pred)
gt_bbox = bbox(mask_gt)
print("pred bbox", pred_bbox)
print("gt bbox", gt_bbox)

# Check whether predicted mask has any voxels inside the ground truth bounding box
if gt_bbox is not None:
    z0, z1, y0, y1, x0, x1 = gt_bbox
    overlap = mask_pred[z0 : z1 + 1, y0 : y1 + 1, x0 : x1 + 1].sum()
    print("pred inside gt bbox", overlap)

print("pred unique", np.unique(mask_pred))
print("gt unique", np.unique(mask_gt))
