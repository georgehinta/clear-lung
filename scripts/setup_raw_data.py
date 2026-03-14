from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List


PROJECT_RAW_ROOT = Path("data/raw/QIN_LUNG_CT")

RAW_SUBDIRS = [
    "downloads",
    "extracted",
    "images",
    "masks",
    "manifests",
]

SUPPORTED_IMAGE_SUFFIXES = [
    ".nii",
    ".nii.gz",
    ".dcm",
    ".mhd",
    ".mha",
    ".nrrd",
]

MASK_HINT_KEYWORDS = [
    "mask",
    "seg",
    "label",
    "lung",
    "roi",
]

README_TEXT = """CLEAR-LUNG Raw Dataset Setup
================================

Dataset:
QIN Lung CT Segmentation Dataset (TCIA)

Expected workflow
-----------------
1. Download the dataset manually from the TCIA page.
2. Place downloaded archives or files into:
   data/raw/QIN_LUNG_CT/downloads/

3. Extract archives into:
   data/raw/QIN_LUNG_CT/extracted/

4. If needed, reorganize files so that image volumes and masks are easier to locate:
   - images -> data/raw/QIN_LUNG_CT/images/
   - masks  -> data/raw/QIN_LUNG_CT/masks/

5. Run:
   python scripts/setup_raw_data.py --validate

6. Then run the preparation script:
   python scripts/prepare_qin_dataset.py --raw-root data/raw/QIN_LUNG_CT --processed-root data/processed

Recommended raw structure
-------------------------
data/raw/QIN_LUNG_CT/
    downloads/
    extracted/
    images/
    masks/
    manifests/

Notes
-----
- This project does NOT commit raw medical imaging data to git.
- If the dataset remains in mixed nested folders inside extracted/, the preparation script may need
  case pairing logic adapted to the actual TCIA folder layout.
- Preferred formats for this project are .nii / .nii.gz when available.
"""


def create_directories(raw_root: Path) -> None:
    raw_root.mkdir(parents=True, exist_ok=True)
    for subdir in RAW_SUBDIRS:
        (raw_root / subdir).mkdir(parents=True, exist_ok=True)

    readme_path = raw_root / "README_RAW_DATA.txt"
    if not readme_path.exists():
        readme_path.write_text(README_TEXT, encoding="utf-8")


def find_files(root: Path) -> List[Path]:
    files: List[Path] = []

    for path in root.rglob("*"):
        if not path.is_file():
            continue

        name_lower = path.name.lower()

        if name_lower.endswith(".nii") or name_lower.endswith(".nii.gz"):
            files.append(path)
        elif path.suffix.lower() in {".dcm", ".mhd", ".mha", ".nrrd"}:
            files.append(path)

    return sorted(files)


def is_mask_file(path: Path) -> bool:
    name = path.name.lower()
    return any(keyword in name for keyword in MASK_HINT_KEYWORDS)


def summarize_files(raw_root: Path) -> Dict[str, int]:
    all_supported = find_files(raw_root)

    summary = {
        "total_supported_files": len(all_supported),
        "nifti_files": 0,
        "dicom_files": 0,
        "other_medical_files": 0,
        "possible_mask_files": 0,
        "possible_image_files": 0,
    }

    for path in all_supported:
        name_lower = path.name.lower()

        if name_lower.endswith(".nii") or name_lower.endswith(".nii.gz"):
            summary["nifti_files"] += 1
        elif path.suffix.lower() == ".dcm":
            summary["dicom_files"] += 1
        else:
            summary["other_medical_files"] += 1

        if is_mask_file(path):
            summary["possible_mask_files"] += 1
        else:
            summary["possible_image_files"] += 1

    return summary


def print_directory_tree(root: Path, max_depth: int = 2, prefix: str = "") -> None:
    if not root.exists():
        print(f"{root} [missing]")
        return

    print(root)

    def _walk(current: Path, depth: int, prefix: str) -> None:
        if depth >= max_depth:
            return

        children = sorted(current.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        for i, child in enumerate(children):
            connector = "└── " if i == len(children) - 1 else "├── "
            print(prefix + connector + child.name)

            if child.is_dir():
                extension = "    " if i == len(children) - 1 else "│   "
                _walk(child, depth + 1, prefix + extension)

    _walk(root, 0, "")


def validate_raw_dataset(raw_root: Path, verbose: bool = True) -> bool:
    if not raw_root.exists():
        print(f"[ERROR] Raw root does not exist: {raw_root}")
        return False

    missing_subdirs = [subdir for subdir in RAW_SUBDIRS if not (raw_root / subdir).exists()]
    if missing_subdirs:
        print("[WARN] Missing expected subdirectories:")
        for subdir in missing_subdirs:
            print(f"  - {raw_root / subdir}")

    summary = summarize_files(raw_root)

    if verbose:
        print("\n[RAW DATA VALIDATION SUMMARY]")
        for key, value in summary.items():
            print(f"  {key}: {value}")

    total = summary["total_supported_files"]
    mask_like = summary["possible_mask_files"]
    image_like = summary["possible_image_files"]

    if total == 0:
        print("\n[STATUS] No supported medical imaging files found yet.")
        print("Expected file types include: .nii, .nii.gz, .dcm, .mhd, .mha, .nrrd")
        print(f"Place downloaded/extracted QIN dataset files under: {raw_root}")
        return False

    print("\n[STATUS] Supported medical imaging files were found.")

    if mask_like == 0:
        print("[WARN] No obvious mask files detected by filename keywords.")
        print("       This may be fine if masks are stored with different names.")
    if image_like == 0:
        print("[WARN] No obvious image files detected.")

    print("[NEXT] Inspect the raw folder layout and then implement or run prepare_qin_dataset.py.")
    return True


def print_instructions(raw_root: Path) -> None:
    print("\n[CLEAR-LUNG RAW DATA SETUP]")
    print(f"Raw dataset root: {raw_root}")
    print("\nExpected subdirectories:")
    for subdir in RAW_SUBDIRS:
        print(f"  - {raw_root / subdir}")

    print("\nWhat to do next:")
    print("  1. Download the QIN Lung CT dataset manually from TCIA.")
    print(f"  2. Place archives in:   {raw_root / 'downloads'}")
    print(f"  3. Extract files into:  {raw_root / 'extracted'}")
    print("  4. Optionally reorganize image files into images/ and masks into masks/")
    print("  5. Run this validator:")
    print("     python scripts/setup_raw_data.py --validate")
    print("  6. Then run dataset preparation:")
    print("     python scripts/prepare_qin_dataset.py --raw-root data/raw/QIN_LUNG_CT --processed-root data/processed")


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize and validate raw QIN dataset folder structure.")
    parser.add_argument(
        "--raw-root",
        type=str,
        default=str(PROJECT_RAW_ROOT),
        help="Root directory for raw QIN dataset storage.",
    )
    parser.add_argument(
        "--init",
        action="store_true",
        help="Create raw dataset folder structure and instruction file.",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate whether the raw dataset appears to be present.",
    )
    parser.add_argument(
        "--tree",
        action="store_true",
        help="Print a small directory tree summary.",
    )

    args = parser.parse_args()
    raw_root = Path(args.raw_root)

    no_flags = not (args.init or args.validate or args.tree)

    if args.init or no_flags:
        create_directories(raw_root)
        print(f"[OK] Initialized raw dataset structure at: {raw_root}")
        print_instructions(raw_root)

    if args.tree or no_flags:
        print("\n[DIRECTORY TREE]")
        print_directory_tree(raw_root, max_depth=2)

    if args.validate or no_flags:
        print()
        validate_raw_dataset(raw_root, verbose=True)


if __name__ == "__main__":
    main()