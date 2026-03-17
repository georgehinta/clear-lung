from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pydicom

# Ensure project root is on sys.path so we can import src modules no matter where
# this script is invoked from.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.io.dicom_ct import load_ct_series
from src.io.dicom_seg import get_referenced_ct_series_uid, load_segmentation


# ============================================================
# Data models
# ============================================================

@dataclass
class SeriesInfo:
    patient_id: str
    study_uid: str
    series_uid: str
    modality: str
    series_description: str
    series_dir: str
    num_files: int
    sample_file: str


@dataclass
class CaseMatch:
    case_id: str
    patient_id: str
    study_uid: str
    ct_series: SeriesInfo
    seg_series: SeriesInfo


# ============================================================
# Utility functions
# ============================================================

def read_dicom_header(dcm_path: Path) -> pydicom.dataset.FileDataset:
    return pydicom.dcmread(str(dcm_path), stop_before_pixels=True, force=True)


def safe_get(ds: pydicom.dataset.FileDataset, key: str, default: Any = "") -> Any:
    return getattr(ds, key, default)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


# ============================================================
# Raw series discovery
# ============================================================

def find_all_dicom_files(root: Path) -> List[Path]:
    dicoms: List[Path] = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() == ".dcm":
            dicoms.append(p)
    return sorted(dicoms)


def group_files_by_series_uid(dicom_files: List[Path]) -> Dict[str, List[Path]]:
    grouped: Dict[str, List[Path]] = {}

    for dcm_path in dicom_files:
        try:
            ds = read_dicom_header(dcm_path)
            series_uid = safe_get(ds, "SeriesInstanceUID", None)
            if series_uid is None:
                continue
            grouped.setdefault(series_uid, []).append(dcm_path)
        except Exception as e:
            print(f"[WARN] Failed to read DICOM header: {dcm_path} ({e})")

    return grouped


def build_series_info(series_uid: str, files: List[Path]) -> Optional[SeriesInfo]:
    if not files:
        return None

    sample = files[0]

    try:
        ds = read_dicom_header(sample)
    except Exception as e:
        print(f"[WARN] Could not read sample file for series {series_uid}: {e}")
        return None

    series_dir = str(sample.parent)

    return SeriesInfo(
        patient_id=str(safe_get(ds, "PatientID", "UNKNOWN_PATIENT")),
        study_uid=str(safe_get(ds, "StudyInstanceUID", "UNKNOWN_STUDY")),
        series_uid=str(series_uid),
        modality=str(safe_get(ds, "Modality", "UNKNOWN")),
        series_description=str(safe_get(ds, "SeriesDescription", "")),
        series_dir=series_dir,
        num_files=len(files),
        sample_file=str(sample),
    )


def discover_series(extracted_root: Path) -> List[SeriesInfo]:
    dicom_files = find_all_dicom_files(extracted_root)

    if not dicom_files:
        raise RuntimeError(f"No DICOM files found under: {extracted_root}")

    grouped = group_files_by_series_uid(dicom_files)

    series_list: List[SeriesInfo] = []
    for series_uid, files in grouped.items():
        info = build_series_info(series_uid, files)
        if info is not None:
            series_list.append(info)

    return sorted(
        series_list,
        key=lambda s: (s.patient_id, s.study_uid, s.modality, s.series_description, s.series_uid),
    )


# ============================================================
# Series classification
# ============================================================

def classify_series(info: SeriesInfo) -> str:
    modality = info.modality.upper().strip()
    desc = info.series_description.lower().strip()

    if modality == "CT":
        return "CT"

    if modality == "SEG":
        return "SEG"

    # Fallback heuristics
    if "seg" in desc or "segment" in desc or "label" in desc:
        return "SEG"

    return "UNKNOWN"


def print_series_summary(series_list: List[SeriesInfo]) -> None:
    print("\n[DISCOVERED SERIES]")
    for s in series_list:
        kind = classify_series(s)
        print(
            f"  patient={s.patient_id} | study={s.study_uid[:12]}... "
            f"| modality={s.modality:>4} | kind={kind:>7} | files={s.num_files:>4} "
            f"| desc={s.series_description}"
        )


# ============================================================
# CT / SEG matching
# ============================================================

def match_ct_and_seg(series_list: List[SeriesInfo], limit: Optional[int] = None) -> List[CaseMatch]:
    by_patient_study: Dict[Tuple[str, str], List[SeriesInfo]] = {}

    for s in series_list:
        key = (s.patient_id, s.study_uid)
        by_patient_study.setdefault(key, []).append(s)

    matches: List[CaseMatch] = []
    case_counter = 1

    for (patient_id, study_uid), group in sorted(by_patient_study.items()):
        ct_series = [s for s in group if classify_series(s) == "CT"]
        seg_series = [s for s in group if classify_series(s) == "SEG"]

        if not ct_series or not seg_series:
            continue

        # Build a lookup for CT series by SeriesInstanceUID so SEG can reference it.
        ct_by_series_uid = {s.series_uid: s for s in ct_series}

        for seg in seg_series:
            ct = None

            # If the SEG references a specific CT series, prefer that.
            ref_uid = get_referenced_ct_series_uid(Path(seg.series_dir))
            if ref_uid:
                ct = ct_by_series_uid.get(ref_uid)

            # Fallback: take the first CT series in the study.
            if ct is None:
                ct = ct_series[0]

            match = CaseMatch(
                case_id=f"case_{case_counter:03d}",
                patient_id=patient_id,
                study_uid=study_uid,
                ct_series=ct,
                seg_series=seg,
            )
            matches.append(match)
            case_counter += 1

            if limit is not None and len(matches) >= limit:
                break

        if limit is not None and len(matches) >= limit:
            break

    return matches


def print_matches(matches: List[CaseMatch]) -> None:
    print("\n[MATCHED CASES]")
    for m in matches:
        print(
            f"  {m.case_id}: patient={m.patient_id} | "
            f"CT={Path(m.ct_series.series_dir).name} | "
            f"SEG={Path(m.seg_series.series_dir).name}"
        )


# ============================================================
# Case building helpers
# ============================================================

def load_case_from_match(match: CaseMatch) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float], Dict[str, Any]]:
    """Load CT + SEG for a matched case."""

    ct, spacing_zyx, ct_meta = load_ct_series(Path(match.ct_series.series_dir))
    mask = load_segmentation(Path(match.seg_series.series_dir), ct.shape)

    return ct, mask, spacing_zyx, ct_meta


# ============================================================
# Validation and saving
# ============================================================

def validate_case(case_id: str, ct: np.ndarray, mask: np.ndarray) -> None:
    if ct.ndim != 3:
        raise ValueError(f"{case_id}: CT must be 3D, got {ct.shape}")
    if mask.ndim != 3:
        raise ValueError(f"{case_id}: mask must be 3D, got {mask.shape}")
    if ct.shape != mask.shape:
        raise ValueError(f"{case_id}: shape mismatch CT {ct.shape} vs mask {mask.shape}")


def save_case(
    out_root: Path,
    case_id: str,
    ct: np.ndarray,
    mask: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
    case_meta: Dict[str, Any],
) -> None:
    # Write into a temporary directory and rename atomically to avoid leaving
    # partially written cases behind if the script is interrupted.
    case_dir = out_root / case_id
    if case_dir.exists():
        # Already exists (assume completed)
        return

    tmp_dir = out_root / f"{case_id}.tmp"
    if tmp_dir.exists():
        import shutil

        shutil.rmtree(tmp_dir)

    ensure_dir(tmp_dir)

    np.save(tmp_dir / "ct.npy", ct.astype(np.int16))
    np.save(tmp_dir / "mask.npy", mask.astype(np.uint8))

    # Avoid expensive np.unique on large masks; this is typically binary.
    if mask.dtype == np.bool_:
        mask_labels = [0, 1] if mask.any() else [0]
    else:
        # For non-boolean masks, infer labels from min/max and presence of 1.
        has_one = bool((mask == 1).any())
        mask_labels = [0, 1] if has_one else [0]

    meta_json = {
        "case_id": case_id,
        "shape": list(ct.shape),
        "spacing_zyx": list(spacing_zyx),
        "dtype_ct": "int16",
        "dtype_mask": "uint8",
        "mask_labels": mask_labels,
        **case_meta,
    }

    with open(tmp_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_json, f, indent=2)

    tmp_dir.replace(case_dir)


# ============================================================
# Main pipeline
# ============================================================

def prepare_cases(raw_root: Path, processed_root: Path, limit: Optional[int]) -> None:
    extracted_root = raw_root / "extracted"

    if not extracted_root.exists():
        raise FileNotFoundError(f"Extracted raw data folder not found: {extracted_root}")

    print(f"[INFO] Scanning raw dataset under: {extracted_root}")
    series_list = discover_series(extracted_root)
    print_series_summary(series_list)

    matches = match_ct_and_seg(series_list, limit=limit)
    if not matches:
        raise RuntimeError(
            "No CT/SEG matches found. Inspect the downloaded folder structure and series metadata."
        )

    print_matches(matches)
    ensure_dir(processed_root)

    index_rows = []

    for match in matches:
        print(f"\n[PROCESSING] {match.case_id} | patient={match.patient_id}")

        ct, mask, spacing_zyx, ct_meta = load_case_from_match(match)

        validate_case(match.case_id, ct, mask)

        case_meta = {
            "patient_id": match.patient_id,
            "study_uid": match.study_uid,
            "ct_series": asdict(match.ct_series),
            "seg_series": asdict(match.seg_series),
            "ct_meta": ct_meta,
            "notes": "SEG loader decodes binary mask from DICOM SEG using PixelData bits.",
        }

        save_case(
            out_root=processed_root,
            case_id=match.case_id,
            ct=ct,
            mask=mask,
            spacing_zyx=spacing_zyx,
            case_meta=case_meta,
        )

        index_rows.append(
            {
                "case_id": match.case_id,
                "patient_id": match.patient_id,
                "study_uid": match.study_uid,
                "ct_series_uid": match.ct_series.series_uid,
                "seg_series_uid": match.seg_series.series_uid,
                "ct_shape": "x".join(map(str, ct.shape)),
                "spacing_zyx": ",".join(map(str, spacing_zyx)),
            }
        )

        print(
            f"[SAVED] {match.case_id} | shape={ct.shape} | spacing={spacing_zyx} "
            f"| out={processed_root / match.case_id}"
        )

    # Write a simple index file listing processed cases (for easy consumption by teammates)
    if index_rows:
        import csv

        index_path = processed_root / "processed_index.csv"
        fieldnames = list(index_rows[0].keys())
        with open(index_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(index_rows)

        print(f"[INDEX] wrote {len(index_rows)} cases to {index_path}")

    print("\n[DONE] Dataset preparation finished.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare QIN Lung CT dataset into processed NumPy format.")
    parser.add_argument(
        "--raw-root",
        type=str,
        required=True,
        help="Path to raw dataset root (e.g. data/raw/QIN_LUNG_CT)",
    )
    parser.add_argument(
        "--processed-root",
        type=str,
        required=True,
        help="Path to processed dataset root (e.g. data/processed)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of matched cases to process",
    )

    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    processed_root = Path(args.processed_root)

    prepare_cases(
        raw_root=raw_root,
        processed_root=processed_root,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()