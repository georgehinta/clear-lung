#!/usr/bin/env python3
"""Convenience entrypoint for running the CLEAR-LUNG pipeline.

This script ensures the project package root is on sys.path, so that the
`src` package can be imported even when the current working directory is not the
project root.

Usage:
  python run.py --config configs/quick_test.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.main import main  # noqa: E402

if __name__ == "__main__":
    main()
