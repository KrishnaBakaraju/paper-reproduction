"""CLI runner for Member 1 PurpleAir-AQMS alignment and wide dataset construction.

Usage:
    python scripts/run_preprocessing.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.preprocess import run_preprocessing


def main() -> None:
    result = run_preprocessing()
    print(f"Preprocessing COMPLETED. Total rows: {result['row_count']}")
    print(f"  Wide dataset      : {result['wide_csv']}")
    print(f"  Sensor metadata   : {result['sensor_metadata_csv']}")
    print(f"  AQMS handoffs     : {result['aqms_handoff_csv']}")
    print(f"  Quality report    : {result['quality_report_json']}")
    print(f"  Manifest          : {result['manifest_json']}")


if __name__ == "__main__":
    main()
