from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import SimpleITK as sitk


def find_dicom_series(root: Path) -> List[str]:
    """Return list of DICOM series IDs found under `root`."""

    reader = sitk.ImageSeriesReader()
    series_uids = reader.GetGDCMSeriesIDs(str(root)) or []
    return list(series_uids)


def load_ct_series(series_dir: Path) -> Tuple[np.ndarray, Tuple[float, float, float], Dict[str, Any]]:
    """Load a CT DICOM series from a directory.

    Returns:
        ct: numpy array with shape (Z, Y, X)
        spacing: (z, y, x) spacing in mm
        meta: additional metadata extracted from the DICOM series
    """

    reader = sitk.ImageSeriesReader()
    series_uids = reader.GetGDCMSeriesIDs(str(series_dir))
    if not series_uids:
        raise FileNotFoundError(f"No DICOM series found in folder: {series_dir}")

    # If multiple series exist, pick the first one (caller may decide otherwise)
    series_uid = series_uids[0]
    file_names = reader.GetGDCMSeriesFileNames(str(series_dir), series_uid)
    if not file_names:
        raise FileNotFoundError(f"No DICOM files found for series {series_uid} in {series_dir}")

    reader.SetFileNames(file_names)
    image = reader.Execute()

    ct = sitk.GetArrayFromImage(image).astype(np.int16)

    spacing_xyz = image.GetSpacing()  # (x, y, z)
    spacing_zyx = (float(spacing_xyz[2]), float(spacing_xyz[1]), float(spacing_xyz[0]))

    meta: Dict[str, Any] = {
        "series_uid": series_uid,
        "origin_xyz": list(image.GetOrigin()),
        "direction": list(image.GetDirection()),
        "size_xyz": list(image.GetSize()),
        "spacing_xyz": list(image.GetSpacing()),
    }

    return ct, spacing_zyx, meta
