"""Shared experimental protocol for Members 3 and 4 (Stage 0 Protocol Freeze)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.schema import validate_processed_data
from src.missingness.imputation import impute_pm25


DEFAULT_FEATURE_COLUMNS: tuple[str, ...] = (
    "pm25",
    "temperature_c",
    "relative_humidity_pct",
    "wind_speed_mps",
    "wind_direction_deg",
    "latitude",
    "longitude",
    "altitude_m",
)

PREDICTION_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "target_timestamp",
    "sensor_id",
    "y_true",
    "y_pred",
    "model",
    "imputation",
    "availability",
    "run_seed",
    "split",
    "scale",
)


def split_chronological(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> pd.Series:
    """Assign per-sensor chronological 'train', 'validation', and 'test' split labels."""
    proto = (config or {}).get("protocol", {})
    split_cfg = proto.get("split", {})
    train_fraction = float(split_cfg.get("train_fraction", 0.8))
    val_fraction = float(split_cfg.get("val_fraction_of_train", 0.15))

    if not (0.0 < train_fraction < 1.0):
        raise ValueError(f"train_fraction must be in (0, 1), got {train_fraction}.")
    if not (0.0 <= val_fraction < 1.0):
        raise ValueError(f"val_fraction_of_train must be in [0, 1), got {val_fraction}.")

    labels = pd.Series(index=df.index, dtype="string", name="split")
    for _, grp in df.groupby("sensor_id", sort=False):
        ordered_idx = grp.sort_values("timestamp", kind="mergesort").index
        n = len(ordered_idx)
        n_train_total = int(np.floor(n * train_fraction))
        n_val = int(np.floor(n_train_total * val_fraction))
        n_train = n_train_total - n_val

        labels.loc[ordered_idx[:n_train]] = "train"
        labels.loc[ordered_idx[n_train:n_train_total]] = "validation"
        labels.loc[ordered_idx[n_train_total:]] = "test"
    return labels


def impute_meteorology_leakage_safe(
    df: pd.DataFrame,
    split_series: pd.Series | None = None,
) -> pd.DataFrame:
    """Impute missing meteorological covariates without test-to-train leakage.

    1. Contemporaneous per-timestamp spatial mean across available AQMS stations
       at the exact same timestamp ``t`` (circular mean via sin/cos for
       ``wind_direction_deg``).
    2. Fallback for hours where all stations are missing: training-split median
       (or training-split circular mean for ``wind_direction_deg``).
    """
    out = df.copy(deep=True)
    if split_series is not None:
        aligned_splits = split_series.reindex(out.index)
        train_mask = aligned_splits == "train"
        if not bool(train_mask.any()):
            train_mask = pd.Series(True, index=out.index)
    else:
        train_mask = pd.Series(True, index=out.index)

    for col in ("temperature_c", "relative_humidity_pct", "wind_speed_mps"):
        if col in out.columns and out[col].isna().any():
            ts_mean = out.groupby("timestamp", sort=False)[col].transform("mean")
            out[col] = out[col].fillna(ts_mean)
            if out[col].isna().any():
                tr_med = float(out.loc[train_mask, col].median())
                if np.isfinite(tr_med):
                    out[col] = out[col].fillna(tr_med)

    if "wind_direction_deg" in out.columns and out["wind_direction_deg"].isna().any():
        rad = np.deg2rad(out["wind_direction_deg"])
        sin_col = pd.Series(np.sin(rad), index=out.index)
        cos_col = pd.Series(np.cos(rad), index=out.index)
        ts_sin = sin_col.groupby(out["timestamp"], sort=False).transform("mean")
        ts_cos = cos_col.groupby(out["timestamp"], sort=False).transform("mean")
        ts_deg = (np.rad2deg(np.arctan2(ts_sin, ts_cos)) + 360.0) % 360.0
        # Only fill where both ts_sin and ts_cos are finite
        valid_ts = ts_sin.notna() & ts_cos.notna()
        out.loc[out["wind_direction_deg"].isna() & valid_ts, "wind_direction_deg"] = ts_deg[
            out["wind_direction_deg"].isna() & valid_ts
        ]
        if out["wind_direction_deg"].isna().any():
            tr_valid = train_mask & out["wind_direction_deg"].notna()
            if bool(tr_valid.any()):
                tr_rad = np.deg2rad(out.loc[tr_valid, "wind_direction_deg"])
                tr_deg = float((np.rad2deg(np.arctan2(np.sin(tr_rad).mean(), np.cos(tr_rad).mean())) + 360.0) % 360.0)
                out["wind_direction_deg"] = out["wind_direction_deg"].fillna(tr_deg)

    return out


def run_leakage_safe_imputation(
    masked_df: pd.DataFrame,
    method: str,
    config: dict[str, Any],
    *,
    split_series: pd.Series | None = None,
) -> pd.DataFrame:
    """Apply imputation while preventing train/test Kriging variogram leakage."""
    validate_processed_data(masked_df, stage="masked")
    meteo_policy = str(config.get("protocol", {}).get("meteorology_imputation", "none"))
    if meteo_policy == "spatial_train_median":
        work_df = impute_meteorology_leakage_safe(masked_df, split_series=split_series)
    elif meteo_policy == "none":
        work_df = masked_df
    else:
        raise ValueError(
            f"Unsupported meteorology_imputation={meteo_policy!r}; "
            "expected 'none' or 'spatial_train_median'."
        )

    kriging_fit = (
        config.get("missingness", {})
        .get("imputation", {})
        .get("kriging", {})
        .get("variogram_fitting", "pooled_empirical_ols")
    )

    if split_series is not None and method == "kriging" and kriging_fit == "pooled_empirical_ols":
        aligned_splits = split_series.reindex(work_df.index)
        parts: list[pd.DataFrame] = []
        for split_name in ("train", "validation", "test"):
            subset = work_df[aligned_splits == split_name]
            if not subset.empty:
                parts.append(impute_pm25(subset, method=method, config=config))
        imputed = pd.concat(parts, axis=0).sort_values(["sensor_id", "timestamp"], kind="mergesort")
        imputed = imputed.reindex(work_df.index)
    else:
        imputed = impute_pm25(work_df, method=method, config=config)

    validate_processed_data(imputed, stage="imputed")
    return imputed


def _prepare_window_records(
    df: pd.DataFrame,
    lookback: int,
    horizon: int,
    config: dict[str, Any] | None = None,
    *,
    split_series: pd.Series | None = None,
    raw_observed_series: pd.Series | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Extract contiguous, split-safe sliding windows (N, lookback, F) and targets."""
    if lookback < 1 or horizon < 1:
        raise ValueError(f"lookback ({lookback}) and horizon ({horizon}) must be >= 1.")

    proto = (config or {}).get("protocol", {})
    feature_cols = list(proto.get("feature_columns", DEFAULT_FEATURE_COLUMNS))
    na_policy = str(proto.get("covariate_na_policy", "drop_incomplete_windows"))

    work = df.copy(deep=True)
    work["_split"] = (
        split_series.reindex(work.index).astype("string")
        if split_series is not None
        else pd.Series("all", index=work.index, dtype="string")
    )
    work["_raw_observed"] = (
        raw_observed_series.reindex(work.index).astype(bool)
        if raw_observed_series is not None
        else work["pm25_observed"].astype(bool)
    )
    work = work.sort_values(["sensor_id", "timestamp"], kind="mergesort").reset_index(drop=True)

    expected_span = pd.Timedelta(hours=lookback - 1 + horizon)
    x_list: list[np.ndarray] = []
    y_list: list[float] = []
    meta_rows: list[dict[str, Any]] = []

    for sensor_id, grp in work.groupby("sensor_id", sort=False):
        grp = grp.reset_index(drop=True)
        n = len(grp)
        if n < lookback + horizon:
            continue

        feats = grp[feature_cols].to_numpy(dtype=np.float64)
        pm25_vals = grp["pm25"].to_numpy(dtype=np.float64)
        ts_vals = grp["timestamp"].to_numpy()
        splits = grp["_split"].to_numpy()
        obs_flags = grp["_raw_observed"].to_numpy(dtype=bool)

        for origin_idx in range(lookback - 1, n - horizon):
            start_idx = origin_idx - lookback + 1
            target_idx = origin_idx + horizon

            # Contiguity guard: no missing timestamps inside window + horizon
            if pd.Timestamp(ts_vals[target_idx]) - pd.Timestamp(ts_vals[start_idx]) != expected_span:
                continue

            # Split-boundary guard: window and target must belong to the same split
            target_split = str(splits[target_idx])
            if not np.all(splits[start_idx : origin_idx + 1] == target_split):
                continue

            y_val = float(pm25_vals[target_idx])
            if not np.isfinite(y_val):
                continue

            window = feats[start_idx : origin_idx + 1]
            if na_policy == "drop_incomplete_windows" and not np.isfinite(window).all():
                continue

            x_list.append(window)
            y_list.append(y_val)
            meta_rows.append(
                {
                    "timestamp": pd.Timestamp(ts_vals[origin_idx]),
                    "target_timestamp": pd.Timestamp(ts_vals[target_idx]),
                    "sensor_id": str(sensor_id),
                    "pm25_observed": bool(obs_flags[target_idx]),
                    "split": target_split,
                }
            )

    if not x_list:
        empty_x = np.empty((0, lookback, len(feature_cols)), dtype=np.float64)
        empty_y = np.empty((0,), dtype=np.float64)
        empty_meta = pd.DataFrame(
            columns=["timestamp", "target_timestamp", "sensor_id", "pm25_observed", "split"]
        )
        return empty_x, empty_y, empty_meta

    X = np.stack(x_list, axis=0)
    y = np.asarray(y_list, dtype=np.float64)
    meta = pd.DataFrame(meta_rows)
    meta["sensor_id"] = meta["sensor_id"].astype("string")
    meta["split"] = meta["split"].astype("string")
    meta["pm25_observed"] = meta["pm25_observed"].astype(bool)
    return X, y, meta


def build_sequences(
    df: pd.DataFrame,
    lookback: int = 24,
    horizon: int = 1,
    config: dict[str, Any] | None = None,
    *,
    split_series: pd.Series | None = None,
    raw_observed_series: pd.Series | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build 3D sequence tensors (N, lookback, F), targets, and aligned metadata."""
    return _prepare_window_records(
        df,
        lookback=lookback,
        horizon=horizon,
        config=config,
        split_series=split_series,
        raw_observed_series=raw_observed_series,
    )


def build_ml_features(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    split_series: pd.Series | None = None,
    raw_observed_series: pd.Series | None = None,
    return_meta: bool = False,
) -> tuple[pd.DataFrame, pd.Series] | tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Build tabular lag + meteorological + geographic features aligned to 24h->1h targets."""
    proto = (config or {}).get("protocol", {})
    forecast_cfg = proto.get("forecast", {})
    lookback = int(forecast_cfg.get("lookback_hours", 24))
    horizon = int(forecast_cfg.get("horizon_hours", 1))
    feature_cols = list(proto.get("feature_columns", DEFAULT_FEATURE_COLUMNS))
    pm25_idx = feature_cols.index("pm25")

    X_seq, y_arr, meta = _prepare_window_records(
        df,
        lookback=lookback,
        horizon=horizon,
        config=config,
        split_series=split_series,
        raw_observed_series=raw_observed_series,
    )

    lag_names = [f"pm25_lag_{k}" for k in range(lookback, 0, -1)]
    other_cols = [c for c in feature_cols if c != "pm25"]
    other_indices = [feature_cols.index(c) for c in other_cols]

    if len(y_arr) == 0:
        X_df = pd.DataFrame(columns=lag_names + other_cols)
        y_ser = pd.Series(dtype="float64", name="pm25_target")
    else:
        pm25_lags = X_seq[:, :, pm25_idx]  # oldest -> most recent (origin t)
        origin_covs = X_seq[:, -1, other_indices]
        X_df = pd.DataFrame(
            np.hstack([pm25_lags, origin_covs]),
            columns=lag_names + other_cols,
        )
        y_ser = pd.Series(y_arr, dtype="float64", name="pm25_target")

    if return_meta:
        return X_df, y_ser, meta
    return X_df, y_ser


def make_run_id(
    *,
    model: str,
    imputation: str,
    availability: float,
    scale: str = "original",
    seed: int = 42,
) -> str:
    """Create a deterministic experiment run identifier."""
    avail_pct = int(round(float(availability) * 100))
    return f"{model}__{imputation}__avail{avail_pct}__scale-{scale}__seed{int(seed)}"


def save_predictions(predictions: pd.DataFrame, output_path: str | Path) -> Path:
    """Validate prediction schema and write predictions CSV."""
    missing = [c for c in PREDICTION_COLUMNS if c not in predictions.columns]
    if missing:
        raise ValueError(f"Predictions DataFrame missing required columns: {missing}")
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    predictions[list(PREDICTION_COLUMNS)].to_csv(dest, index=False)
    return dest


def upsert_metrics_row(metrics_row: dict[str, Any], metrics_csv: str | Path) -> Path:
    """Insert or update a single experiment metric row keyed by run_id."""
    dest = Path(metrics_csv)
    dest.parent.mkdir(parents=True, exist_ok=True)
    row_df = pd.DataFrame([metrics_row])
    if dest.exists():
        existing = pd.read_csv(dest)
        if "run_id" in existing.columns and "run_id" in row_df.columns:
            existing = existing[existing["run_id"] != metrics_row["run_id"]]
        combined = pd.concat([existing, row_df], ignore_index=True)
    else:
        combined = row_df
    combined.to_csv(dest, index=False)
    return dest
