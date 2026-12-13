"""Data validation and coverage summary utilities for Member 1 datasets."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.common.config import load_config
from src.common.schema import (
    CANONICAL_COLUMNS,
    DatasetStage,
    SchemaValidationError,
    VALID_STAGES,
    load_processed_data,
    validate_processed_data,
)

__all__ = [
    "CANONICAL_COLUMNS",
    "DatasetStage",
    "SchemaValidationError",
    "VALID_STAGES",
    "load_processed_data",
    "summarize_coverage",
    "validate_processed_data",
]


def summarize_coverage(
    df: pd.DataFrame,
    *,
    stage: DatasetStage = "raw",
) -> pd.DataFrame:
    """Compute per-sensor original and current PM2.5 coverage statistics.

    Original coverage fields (``observed_pm25_rows``, ``missing_pm25_rows``,
    ``pm25_coverage_pct``) are derived strictly from ``pm25_observed`` so
    artificial masking or imputation never distorts original missingness.
    Current-state fields (``current_non_null_pm25_rows``,
    ``current_missing_pm25_rows``, ``current_pm25_availability_pct``,
    ``imputed_originally_missing_rows``,
    ``originally_observed_but_currently_missing_rows``) reflect the current
    ``pm25`` column.

    ``artificially_masked_rows`` is ``0`` in ``raw`` stage, equals
    ``originally_observed_but_currently_missing_rows`` in ``masked`` stage,
    and is ``None`` (unavailable without an explicit artificial-mask
    DataFrame) in ``imputed`` stage so residual missingness is never
    mislabeled as artificial masking.

    Does not mutate the input DataFrame.
    """
    validate_processed_data(df, stage=stage, allow_extra_columns=True)

    rows: list[dict[str, object]] = []
    for sensor_id, group in df.groupby("sensor_id", sort=True):
        total_rows = int(len(group))
        orig_observed_mask = group["pm25_observed"]
        current_non_null_mask = group["pm25"].notna()

        orig_observed_pm25 = int(orig_observed_mask.sum())
        orig_missing_pm25 = total_rows - orig_observed_pm25
        orig_coverage_pct = (
            (orig_observed_pm25 / total_rows * 100.0) if total_rows > 0 else 0.0
        )

        current_non_null_pm25 = int(current_non_null_mask.sum())
        current_missing_pm25 = total_rows - current_non_null_pm25
        current_availability_pct = (
            (current_non_null_pm25 / total_rows * 100.0) if total_rows > 0 else 0.0
        )

        orig_obs_currently_missing = int(
            (orig_observed_mask & (~current_non_null_mask)).sum()
        )
        imputed_orig_missing = int(((~orig_observed_mask) & current_non_null_mask).sum())

        if stage == "raw":
            artificially_masked: int | None = 0
        elif stage == "masked":
            artificially_masked = orig_obs_currently_missing
        else:
            # In imputed stage, residual NaNs on originally observed rows cannot
            # be attributed to artificial masking without the separate mask DataFrame.
            artificially_masked = None

        rows.append(
            {
                "sensor_id": str(sensor_id),
                "aqms_id": str(group["aqms_id"].iloc[0]),
                "total_rows": total_rows,
                "observed_pm25_rows": orig_observed_pm25,
                "missing_pm25_rows": orig_missing_pm25,
                "pm25_coverage_pct": round(orig_coverage_pct, 2),
                "current_non_null_pm25_rows": current_non_null_pm25,
                "current_missing_pm25_rows": current_missing_pm25,
                "current_pm25_availability_pct": round(current_availability_pct, 2),
                "imputed_originally_missing_rows": imputed_orig_missing,
                "originally_observed_but_currently_missing_rows": orig_obs_currently_missing,
                "artificially_masked_rows": artificially_masked,
                "start_timestamp": group["timestamp"].min().isoformat(),
                "end_timestamp": group["timestamp"].max().isoformat(),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """CLI entrypoint to validate a canonical CSV dataset and print coverage stats."""
    parser = argparse.ArgumentParser(
        description="Validate a canonical PM2.5 dataset against the project schema."
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help="Path to canonical CSV dataset (defaults to synthetic output path in configs/data.yaml).",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional path to data.yaml configuration file.",
    )
    parser.add_argument(
        "--stage",
        choices=list(VALID_STAGES),
        default="raw",
        help="Pipeline stage for pm25/pm25_observed validation rules (default: raw).",
    )
    args = parser.parse_args()

    cfg = load_config(data_config_path=args.config)
    timezone = cfg["data"]["timezone"]
    target_path = args.path or cfg["data"]["synthetic"]["output_path"]

    df = load_processed_data(
        str(Path(target_path)),
        timezone=timezone,
        stage=args.stage,
    )
    summary = summarize_coverage(df, stage=args.stage)
    print(f"Schema validation PASSED (stage={args.stage}) for: {target_path}")
    print(f"Total rows: {len(df)} | Sensors: {df['sensor_id'].nunique()}")
    print(
        "Note: observed_pm25_rows/missing_pm25_rows reflect original pm25_observed; "
        "current_* columns reflect current pm25."
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
