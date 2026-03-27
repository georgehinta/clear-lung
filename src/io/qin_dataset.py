from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np


@dataclass
class CaseData:
    case_id: str
    ct: np.ndarray
    mask_gt: np.ndarray
    spacing: Tuple[float, float, float]   # (z, y, x)
    meta: Dict[str, Any]


class QINDataset:
    """
    Loader for processed QIN Lung CT cases stored as:

    data/processed/case_xxx/
        ct.npy
        mask.npy
        meta.json
    """

    def __init__(
        self,
        processed_root: str | Path,
        case_ids: Optional[List[str]] = None,
        limit: Optional[int] = None,
        one_per_patient: bool = False,
    ) -> None:
        self.processed_root = Path(processed_root)

        if not self.processed_root.exists():
            raise FileNotFoundError(f"Processed dataset root not found: {self.processed_root}")

        case_dirs = self._discover_cases()

        if case_ids is not None:
            allowed = set(case_ids)
            case_dirs = [p for p in case_dirs if p.name in allowed]

        if one_per_patient:
            case_dirs = self._filter_one_per_patient(case_dirs)

        if limit is not None:
            case_dirs = case_dirs[:limit]

        if not case_dirs:
            raise RuntimeError(f"No processed cases found in: {self.processed_root}")

        self.case_dirs = case_dirs

    def _filter_one_per_patient(self, case_dirs: List[Path]) -> List[Path]:
        """Keep only the first case (alphabetically by case dir name) per patient_id."""
        seen: set = set()
        filtered: List[Path] = []
        for p in case_dirs:
            meta_path = p / "meta.json"
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                patient_id = meta.get("patient_id", p.name)
            except Exception:
                patient_id = p.name
            if patient_id not in seen:
                seen.add(patient_id)
                filtered.append(p)
        return filtered

    def _discover_cases(self) -> List[Path]:
        discovered: List[Path] = []

        for p in sorted(self.processed_root.iterdir()):
            if not p.is_dir():
                continue

            if (p / "ct.npy").exists() and (p / "mask.npy").exists() and (p / "meta.json").exists():
                discovered.append(p)

        return discovered

    def __len__(self) -> int:
        return len(self.case_dirs)

    def __getitem__(self, idx: int) -> CaseData:
        case_dir = self.case_dirs[idx]
        return self._load_case(case_dir)

    def __iter__(self) -> Iterator[CaseData]:
        for case_dir in self.case_dirs:
            yield self._load_case(case_dir)

    def _load_case(self, case_dir: Path) -> CaseData:
        ct = np.load(case_dir / "ct.npy")
        mask = np.load(case_dir / "mask.npy")

        with open(case_dir / "meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)

        spacing = tuple(meta["spacing_zyx"])

        if ct.ndim != 3:
            raise ValueError(f"{case_dir.name}: ct.npy is not 3D: {ct.shape}")
        if mask.ndim != 3:
            raise ValueError(f"{case_dir.name}: mask.npy is not 3D: {mask.shape}")
        if ct.shape != mask.shape:
            raise ValueError(f"{case_dir.name}: CT and mask shape mismatch: {ct.shape} vs {mask.shape}")

        return CaseData(
            case_id=meta.get("case_id", case_dir.name),
            ct=ct,
            mask_gt=mask,
            spacing=spacing,
            meta=meta,
        )