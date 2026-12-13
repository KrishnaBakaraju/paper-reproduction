"""Mean imputation strategy for missing PM2.5 observations (Member 2)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def _extract_mean_cfg(config: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(config, dict):
        return {}
    if "missingness" in config and isinstance(config["missingness"], dict):
        imp = config["missingness"].get("imputation", {})
        if isinstance(imp, dict) and "mean" in imp:
            return dict(imp["mean"])
    if "imputation" in config and isinstance(config["imputation"], dict):
        return dict(config["imputation"].get("mean", {}))
    if "mean" in config and isinstance(config["mean"], dict):
        return dict(config["mean"])
    return dict(config)


def impute_mean(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Impute missing PM2.5 using group mean when >= min_sensor_fraction is available.

    Supported ``grouping_key`` values:
    - ``"timestamp"`` (default): mean across sensors at the matching timestamp.
    - ``"hour_of_day"``: mean across all observations sharing UTC hour 0..23.
    - ``"sensor_hour_of_day"``: mean per (sensor_id, hour 0..23).

    Observed/non-NaN ``pm25`` values and ``pm25_observed`` are never modified.
    """
    mean_cfg = _extract_mean_cfg(config)
    grouping_key = str(mean_cfg.get("grouping_key", "timestamp"))
    min_fraction = float(mean_cfg.get("min_sensor_fraction", 0.5))
    if not (0.0 < min_fraction <= 1.0):
        raise ValueError(f"min_sensor_fraction must be in (0, 1], got {min_fraction}.")

    result = df.copy(deep=True)
    missing_mask = result["pm25"].isna()
    n_missing_initial = int(missing_mask.sum())

    if n_missing_initial == 0:
        return result, {
            "method": "mean",
            "grouping_key": grouping_key,
            "min_sensor_fraction": min_fraction,
            "imputed_count": 0,
            "skipped_below_threshold": 0,
            "observations_used_per_imputed_row": [],
        }

    if grouping_key == "timestamp":
        group_cols: list[str] | pd.Series = ["timestamp"]
        n_total_sensors = max(1, int(result["sensor_id"].nunique()))
        min_obs_required = max(1, int(math.ceil(min_fraction * n_total_sensors)))
        stats = result.groupby("timestamp", sort=False)["pm25"].agg(["count", "mean"])
        row_counts = result["timestamp"].map(stats["count"]).to_numpy(dtype=np.int64)
        row_means = result["timestamp"].map(stats["mean"]).to_numpy(dtype=np.float64)
        eligible = missing_mask.to_numpy(dtype=bool) & (row_counts >= min_obs_required)
    elif grouping_key == "hour_of_day":
        hod = result["timestamp"].dt.hour
        tmp = pd.DataFrame({"_hod": hod, "pm25": result["pm25"], "sensor_id": result["sensor_id"]})
        stats = tmp.groupby("_hod", sort=False)["pm25"].agg(
            count="count",
            total="size",
            mean="mean",
        )
        row_counts = hod.map(stats["count"]).to_numpy(dtype=np.int64)
        row_totals = hod.map(stats["total"]).to_numpy(dtype=np.int64)
        row_means = hod.map(stats["mean"]).to_numpy(dtype=np.float64)
        min_req = np.maximum(1, np.ceil(min_fraction * row_totals).astype(np.int64))
        eligible = missing_mask.to_numpy(dtype=bool) & (row_counts >= min_req)
    elif grouping_key == "sensor_hour_of_day":
        hod = result["timestamp"].dt.hour
        tmp = pd.DataFrame({"sensor_id": result["sensor_id"], "_hod": hod, "pm25": result["pm25"]})
        stats = tmp.groupby(["sensor_id", "_hod"], sort=False)["pm25"].agg(
            count="count",
            total="size",
            mean="mean",
        )
        idx = pd.MultiIndex.from_arrays([result["sensor_id"], hod], names=["sensor_id", "_hod"])
        row_counts = stats["count"].reindex(idx).to_numpy(dtype=np.int64)
        row_totals = stats["total"].reindex(idx).to_numpy(dtype=np.int64)
        row_means = stats["mean"].reindex(idx).to_numpy(dtype=np.float64)
        min_req = np.maximum(1, np.ceil(min_fraction * row_totals).astype(np.int64))
        eligible = missing_mask.to_numpy(dtype=bool) & (row_counts >= min_req)
    else:
        raise ValueError(
            f"Unsupported mean grouping_key={grouping_key!r}; "
            "expected 'timestamp', 'hour_of_day', or 'sensor_hour_of_day'."
        )

    pm25_vals = result["pm25"].to_numpy(dtype=np.float64, copy=True)
    pm25_vals[eligible] = row_means[eligible]
    result["pm25"] = pm25_vals

    imputed_count = int(eligible.sum())
    skipped_count = n_missing_initial - imputed_count
    obs_used = row_counts[eligible].tolist()

    return result, {
        "method": "mean",
        "grouping_key": grouping_key,
        "min_sensor_fraction": min_fraction,
        "imputed_count": imputed_count,
        "skipped_below_threshold": skipped_count,
        "observations_used_per_imputed_row": obs_used,
    }
