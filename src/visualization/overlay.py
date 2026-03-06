"""
Save segmentation overlay plot (CT + predicted mask)

Author: Frank
"""
import os
import numpy as np
import matplotlib.pyplot as plt

def save_segmentation_overlay(
    ct: np.ndarray,
    pred_mask: np.ndarray,
    case_id: int,
    noise_level: float,
    save_root: str = "results/figures/overlays",
    slice_idx: int = None
) -> None:
    
    # Create save directory if not exists
    os.makedirs(save_root, exist_ok=True)
    
    # Select middle slice if index not provided 
    if slice_idx is None:
        slice_idx = ct.shape[0] // 2
    
    # Extract 2D slices for visualization
    ct_slice = ct[slice_idx, :, :]
    mask_slice = pred_mask[slice_idx, :, :]
    
    # Normalize CT slice (HU window for lung: -1000 to 400)
    ct_slice = np.clip(ct_slice, -1000, 400)
    ct_slice = (ct_slice - ct_slice.min()) / (ct_slice.max() - ct_slice.min())  
    
    # Generate overlay plot (align with team visualization standards)
    plt.figure(figsize=(10, 8))
    plt.imshow(ct_slice, cmap="gray")
    plt.imshow(mask_slice, cmap="Reds", alpha=0.5, vmin=0, vmax=1)  # Red overlay (50% opacity)
    plt.axis("off")
    plt.title(f"Case {case_id} - Noise Level {noise_level} - Slice {slice_idx}")
    
    # Save plot with unique filename
    save_filename = f"case_{case_id}_noise_{noise_level}_slice_{slice_idx}.png"
    save_path = os.path.join(save_root, save_filename)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"Segmentation overlay saved: {save_path}")