from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pydicom


def _decode_segmentation(ds: pydicom.dataset.Dataset) -> np.ndarray:
    """Decode a DICOM SEG dataset into a 3D uint8 mask.

    Supports standard DICOM SEG where PixelData contains packed bits.
    """

    rows = int(getattr(ds, "Rows", 0))
    cols = int(getattr(ds, "Columns", 0))
    n_frames = int(getattr(ds, "NumberOfFrames", 0))

    if rows <= 0 or cols <= 0 or n_frames <= 0:
        raise ValueError("SEG missing Rows/Columns/NumberOfFrames")

    pixel_data = ds.PixelData
    bits = np.unpackbits(np.frombuffer(pixel_data, dtype=np.uint8), bitorder="big")

    expected = n_frames * rows * cols
    if bits.size < expected:
        raise ValueError(
            f"SEG PixelData too small: got {bits.size} bits, expected {expected}"
        )

    bits = bits[:expected]
    mask = bits.reshape((n_frames, rows, cols)).astype(np.uint8)

    return mask


def get_referenced_ct_series_uid(seg_dir: Path) -> Optional[str]:
    """Return the SeriesInstanceUID referenced by the SEG object (if any)."""

    dicoms = sorted([p for p in seg_dir.glob("*.dcm") if p.is_file()])
    if not dicoms:
        return None

    ds = pydicom.dcmread(str(dicoms[0]), stop_before_pixels=True, force=True)
    ref_seq = getattr(ds, "ReferencedSeriesSequence", None)
    if not ref_seq:
        return None

    first = ref_seq[0]
    return getattr(first, "SeriesInstanceUID", None)


def load_segmentation(seg_dir: Path, reference_shape: Tuple[int, int, int]) -> np.ndarray:
    """Load a DICOM SEG series directory and return a 3D mask.

    Args:
        seg_dir: folder containing SEG DICOM file(s)
        reference_shape: shape of the target CT volume (z,y,x) for validation

    Returns:
        mask: uint8 array shaped (z,y,x)
    """

    dicoms = sorted([p for p in seg_dir.glob("*.dcm") if p.is_file()])
    if not dicoms:
        raise FileNotFoundError(f"No DICOM files found in SEG folder: {seg_dir}")

    ds = pydicom.dcmread(str(dicoms[0]), force=True)
    mask = _decode_segmentation(ds)

    if mask.shape != reference_shape:
        raise ValueError(f"SEG shape {mask.shape} does not match CT shape {reference_shape}")

    return mask
