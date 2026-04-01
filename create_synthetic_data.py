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
    
    ct = np.random.normal(-500, 50, (100, 100, 100)).astype(np.float32)  # Lung HU ~ -500
    
    # Add body/chest wall (lighter HU values)
    body_mask = np.ones((100, 100, 100), dtype=bool)
    for i in range(100):
        for j in range(100):
            dist = np.sqrt((i - 50)**2 + (j - 50)**2)
            if dist > 45:
                body_mask[i, j, :] = False
    
    ct[~body_mask] = np.random.normal(30, 20, np.sum(~body_mask)).astype(np.float32)  # Soft tissue
    
    # Create synthetic lung mask (ellipsoid shape)
    mask = np.zeros((100, 100, 100), dtype=np.uint8)
    for i in range(100):
        for j in range(100):
            for k in range(100):
                # Left and right lungs
                left_dist = np.sqrt(((i - 50)/30)**2 + ((j - 35)/40)**2 + ((k - 50)/45)**2)
                right_dist = np.sqrt(((i - 50)/30)**2 + ((j - 65)/40)**2 + ((k - 50)/45)**2)
                
                if left_dist < 1.0 or right_dist < 1.0:
                    mask[i, j, k] = 1
    
    # Save as numpy arrays
    np.save(case_dir / "ct.npy", ct)
    np.save(case_dir / "mask.npy", mask)
    
    # Create metadata
    meta = {
        "case_id": case_id,
        "modality": "DICOM_CT",
        "original_shape": [100, 100, 100],
        "original_spacing": [1.0, 1.0, 1.0],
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
