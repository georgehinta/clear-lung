"""Wrapper script for dataset preparation.

This script exists as a convenience so team members can run a single
`prepare_data.py` entrypoint without needing to remember the longer
`prepare_qin_dataset.py` filename.

It delegates to `scripts/prepare_qin_dataset.py` and supports the same flags.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare raw QIN dataset into processed NumPy format (wrapper)."
    )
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

    script_path = Path(__file__).resolve().parent / "prepare_qin_dataset.py"

    cmd = [
        sys.executable,
        str(script_path),
        "--raw-root",
        args.raw_root,
        "--processed-root",
        args.processed_root,
    ]

    if args.limit is not None:
        cmd += ["--limit", str(args.limit)]

    result = subprocess.run(cmd, check=False)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
