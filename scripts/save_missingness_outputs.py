"""Save shared masks and imputed datasets for Members 3 and 4."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.common.config import load_config
from src.common.schema import load_processed_data, validate_processed_data
from src.missingness.imputation import impute_pm25
from src.missingness.masks import apply_missing_mask, generate_missing_mask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=None, help="12-column canonical CSV (default: synthetic)")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    cfg = load_config()
    in_path = args.input or cfg["data"]["synthetic"]["output_path"]
    raw = load_processed_data(in_path, timezone=cfg["data"]["timezone"], stage="raw")
    seed = int(cfg["missingness"]["seed"])

    mask_dir = Path(args.out_dir) / "masks"
    imp_dir = Path(args.out_dir) / "imputed"
    mask_dir.mkdir(parents=True, exist_ok=True)
    imp_dir.mkdir(parents=True, exist_ok=True)

    for availability in cfg["missingness"]["availability_levels"]:
        pct = int(round(availability * 100))
        mask = generate_missing_mask(raw, availability, seed, cfg)
        mask.to_csv(mask_dir / f"mask_avail{pct}_seed{seed}.csv", index=False)

        masked = apply_missing_mask(raw, mask)
        for method in cfg["missingness"]["imputation_methods"]:
            out = impute_pm25(masked, method, cfg)
            validate_processed_data(out, stage="imputed")
            dest = imp_dir / f"imputed_avail{pct}_{method}_seed{seed}.csv"
            out.to_csv(dest, index=False)
            print(f"saved {dest}  rows={len(out)}  nan={int(out['pm25'].isna().sum())}")


if __name__ == "__main__":
    main()