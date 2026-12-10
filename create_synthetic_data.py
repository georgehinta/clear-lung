#!/usr/bin/env python3
"""Create synthetic test data for CLEAR-LUNG pipeline testing."""

import json
from pathlib import Path
import numpy as np
from scipy import ndimage

def create_synthetic_case(case_id: str, output_dir: Path):
    """Create a synthetic CT case with lung mask."""
    case_dir = output_dir / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    
    # Create synthetic CT volume (100x100x100)
    # Simulate lung tissue (darker HU values)
    np.random.seed(hash(case_id) % 2**32)
    
    i, j, k = np.ogrid[:100, :100, :100]

    # Body: a cylinder of soft tissue (~40 HU) surrounded by outside air (~-1000 HU)
    body_mask = np.broadcast_to((i - 50) ** 2 + (j - 50) ** 2 <= 45 ** 2, (100, 100, 100))
    ct = np.random.normal(-1000, 10, (100, 100, 100)).astype(np.float32)
    ct[body_mask] = np.random.normal(40, 20, int(body_mask.sum())).astype(np.float32)

    # Lungs: two separate ellipsoids of air-filled tissue (~-850 HU) inside the body
    left = ((i - 50) / 30) ** 2 + ((j - 32) / 14) ** 2 + ((k - 50) / 40) ** 2 < 1.0
    right = ((i - 50) / 30) ** 2 + ((j - 68) / 14) ** 2 + ((k - 50) / 40) ** 2 < 1.0
    mask = (left | right).astype(np.uint8)
    ct[mask == 1] = np.random.normal(-850, 50, int(mask.sum())).astype(np.float32)
    
    # Save as numpy arrays
    np.save(case_dir / "ct.npy", ct)
    np.save(case_dir / "mask.npy", mask)
    
    # Create metadata
    meta = {
        "case_id": case_id,
        "modality": "DICOM_CT",
        "original_shape": [100, 100, 100],
        "original_spacing": [1.0, 1.0, 1.0],
        "spacing_zyx": [1.0, 1.0, 1.0],
        "hu_min": float(ct.min()),
        "hu_max": float(ct.max()),
    }
    
    with open(case_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    
    print(f"Created synthetic case: {case_id}")

def main():
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create 3 synthetic cases
    for i in range(1, 4):
        case_id = f"case_{i:03d}"
        create_synthetic_case(case_id, output_dir)
    
    print(f"\nSynthetic dataset created at {output_dir}")
    print("You can now run: python run.py --config configs/quick_test.yaml")

if __name__ == "__main__":
    main()
