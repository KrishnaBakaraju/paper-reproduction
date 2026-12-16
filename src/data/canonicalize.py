"""Wide-to-canonical 12-column dataset projection (Stage 0 Shared Protocol)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import get_project_root, load_config
from src.common.schema import CANONICAL_COLUMNS, validate_processed_data


VALID_CHANNEL_STRATEGIES: tuple[str, ...] = (
    "atm_mean",
    "cf1_mean",
    "atm_a",
    "atm_b",
    "cf1_a",
    "cf1_b",
)


def _select_pm25_series(
    wide_df: pd.DataFrame,
    strategy: str,
    ab_qc_max_diff: float | None = None,
    ab_qc_max_pm25: float | None = None,
) -> pd.Series:
    """Compute canonical PM2.5 series from raw PurpleAir A/B channel columns."""
    if strategy not in VALID_CHANNEL_STRATEGIES:
        raise ValueError(
            f"Unsupported pm25_channel_strategy={strategy!r}; "
            f"expected one of {VALID_CHANNEL_STRATEGIES}."
        )

    if strategy in ("atm_mean", "atm_a", "atm_b"):
        a_col, b_col = "pm25_atm_a", "pm25_atm_b"
    else:
        a_col, b_col = "pm25_cf_1_a", "pm25_cf_1_b"

    for col in (a_col, b_col):
        if col not in wide_df.columns:
            raise KeyError(f"Wide dataset is missing required PM2.5 channel column '{col}'.")

    a_vals = pd.to_numeric(wide_df[a_col], errors="coerce")
    b_vals = pd.to_numeric(wide_df[b_col], errors="coerce")

    if ab_qc_max_pm25 is not None:
        a_vals = a_vals.where(a_vals <= float(ab_qc_max_pm25), np.nan)
        b_vals = b_vals.where(b_vals <= float(ab_qc_max_pm25), np.nan)
    if ab_qc_max_diff is not None:
        too_far = (a_vals - b_vals).abs() > float(ab_qc_max_diff)
        a_vals = a_vals.where(~too_far, np.nan)
        b_vals = b_vals.where(~too_far, np.nan)

    if strategy in ("atm_a", "cf1_a"):
        return a_vals.astype("float64")
    if strategy in ("atm_b", "cf1_b"):
        return b_vals.astype("float64")

    # Mean of available channels (preserves single-channel readings when the other is NaN)
    return pd.concat([a_vals, b_vals], axis=1).mean(axis=1, skipna=True).astype("float64")


def wide_to_canonical(
    wide_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Project the 26-column wide research DataFrame into the 12-column canonical schema."""
    proto = (config or {}).get("protocol", {})
    strategy = str(proto.get("pm25_channel_strategy", "atm_mean"))
    ab_qc_max_diff = proto.get("ab_qc_max_diff")
    ab_qc_max_pm25 = proto.get("ab_qc_max_pm25")

    df = wide_df.copy(deep=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    for id_col in ("sensor_id", "aqms_id"):
        df[id_col] = df[id_col].astype("string")

    pm25 = _select_pm25_series(
        df,
        strategy=strategy,
        ab_qc_max_diff=ab_qc_max_diff,
        ab_qc_max_pm25=ab_qc_max_pm25,
    )
    df["pm25"] = pm25
    df["pm25_observed"] = df["pm25"].notna().astype(bool)

    canonical = (
        df[list(CANONICAL_COLUMNS)]
        .sort_values(["sensor_id", "timestamp"], kind="mergesort")
        .reset_index(drop=True)
    )
    validate_processed_data(canonical, stage="raw")
    return canonical


def load_wide_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Load the 26-column wide Edmonton dataset preserving string IDs and UTC timestamps."""
    resolved = (
        Path(path)
        if path is not None
        else get_project_root() / "data" / "processed" / "edmonton_pm25_aqms_2023_2024_wide.csv"
    )
    df = pd.read_csv(
        resolved,
        dtype={
            "sensor_id": "string",
            "aqms_id": "string",
            "aqms_source_station_id": "string",
        },
        parse_dates=["timestamp"],
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def load_canonical_research_dataset(
    config: dict[str, Any] | None = None,
    *,
    wide_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load the real wide research dataset and project it to the 12-column canonical schema."""
    cfg = config if config is not None else load_config()
    wide_df = load_wide_dataset(wide_path)
    return wide_to_canonical(wide_df, cfg)
