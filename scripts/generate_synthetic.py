"""Generate the synthetic integration dataset for cross-member testing.

Usage:
    python scripts/generate_synthetic.py
    python scripts/generate_synthetic.py --seed 42 --output data/synthetic/synthetic_pm25_90d.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure repository root is importable when invoked as a script
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.config import load_config
from src.data.synthetic import generate_synthetic_dataset, save_synthetic_dataset
from src.data.validate import summarize_coverage


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate the SYNTHETIC software-integration dataset "
            "(never represent as actual research data)."
        )
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional path to data.yaml configuration file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed override (defaults to data.synthetic.seed).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output CSV path (defaults to data.synthetic.output_path).",
    )
    args = parser.parse_args()

    cfg = load_config(data_config_path=args.config)
    syn_cfg = cfg["data"]["synthetic"]
    output_path = Path(args.output) if args.output else REPO_ROOT / syn_cfg["output_path"]

    df = generate_synthetic_dataset(cfg, seed=args.seed)
    saved_path = save_synthetic_dataset(df, output_path)
    summary = summarize_coverage(df)

    print("=" * 72)
    print("SYNTHETIC INTEGRATION DATASET GENERATED (FOR SOFTWARE TESTING ONLY)")
    print("=" * 72)
    print(f"Saved path : {saved_path}")
    print(f"Seed       : {args.seed if args.seed is not None else syn_cfg['seed']}")
    print(f"Timezone   : {syn_cfg['timezone']} (provisional engineering convention)")
    print(f"Total rows : {len(df)} ({df['sensor_id'].nunique()} sensors)")
    print()
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
