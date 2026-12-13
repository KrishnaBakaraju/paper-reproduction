"""Geographic K-Nearest Neighbors (Haversine) PM2.5 imputation (Member 2)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


EARTH_RADIUS_KM = 6371.0


def haversine_distance_km(
    lat1: np.ndarray | float,
    lon1: np.ndarray | float,
    lat2: np.ndarray | float,
    lon2: np.ndarray | float,
) -> np.ndarray:
    """Compute great-circle Haversine distance in kilometers."""
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1_r) * np.cos(lat2_r) * (np.sin(dlon / 2.0) ** 2)
    )
    c = 2.0 * np.arcsin(np.minimum(1.0, np.sqrt(a)))
    return EARTH_RADIUS_KM * c


def _extract_knn_cfg(config: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(config, dict):
        return {}
    if "missingness" in config and isinstance(config["missingness"], dict):
        imp = config["missingness"].get("imputation", {})
        if isinstance(imp, dict) and "knn" in imp:
            return dict(imp["knn"])
    if "imputation" in config and isinstance(config["imputation"], dict):
        return dict(config["imputation"].get("knn", {}))
    if "knn" in config and isinstance(config["knn"], dict):
        return dict(config["knn"])
    return dict(config)


def impute_knn(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Impute missing PM2.5 using Haversine K-nearest spatial neighbors per timestamp.

    Unresolved paper parameters (``k``, weighting, zero-distance, tie-handling,
    and minimum neighbors) are read from ``config`` and documented as defaults.
    """
    knn_cfg = _extract_knn_cfg(config)
    k = int(knn_cfg.get("k", 3))
    weighting = str(knn_cfg.get("weighting", "inverse_distance"))
    power = float(knn_cfg.get("power", 1.0))
    eps_km = float(knn_cfg.get("distance_epsilon_km", 1.0e-6))
    zero_policy = str(knn_cfg.get("zero_distance_policy", "exact_mean"))
    min_neighbors = int(knn_cfg.get("min_neighbors", 1))
    tie_handling = str(knn_cfg.get("tie_handling", "deterministic_sensor_id"))

    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    if min_neighbors <= 0:
        raise ValueError(f"min_neighbors must be positive, got {min_neighbors}.")
    if weighting not in ("inverse_distance", "uniform"):
        raise ValueError(
            f"Unsupported KNN weighting={weighting!r}; expected 'inverse_distance' or 'uniform'."
        )
    if zero_policy not in ("exact_mean", "epsilon"):
        raise ValueError(
            f"Unsupported zero_distance_policy={zero_policy!r}; expected 'exact_mean' or 'epsilon'."
        )

    result = df.copy(deep=True)
    missing_mask = result["pm25"].isna()
    if not missing_mask.any():
        return result, {
            "method": "knn",
            "k": k,
            "weighting": weighting,
            "min_neighbors": min_neighbors,
            "imputed_count": 0,
            "skipped_insufficient_neighbors": 0,
            "observations_used_per_imputed_row": [],
        }

    # Build deterministic sensor coordinate table
    sensor_coords = (
        result.groupby("sensor_id", sort=True)[["latitude", "longitude"]]
        .first()
        .dropna()
    )
    sensor_ids = sorted(sensor_coords.index.astype(str).tolist())
    sensor_to_idx = {sid: i for i, sid in enumerate(sensor_ids)}

    lats = sensor_coords.loc[sensor_ids, "latitude"].to_numpy(dtype=np.float64)
    lons = sensor_coords.loc[sensor_ids, "longitude"].to_numpy(dtype=np.float64)
    dist_matrix = haversine_distance_km(
        lats[:, None], lons[:, None], lats[None, :], lons[None, :]
    )

    # Precompute sorted neighbor order for each sensor (excluding self)
    sorted_neighbors: dict[int, list[int]] = {}
    for i in range(len(sensor_ids)):
        others = [j for j in range(len(sensor_ids)) if j != i]
        if tie_handling == "deterministic_sensor_id":
            others.sort(key=lambda j: (float(dist_matrix[i, j]), sensor_ids[j]))
        else:
            others.sort(key=lambda j: float(dist_matrix[i, j]))
        sorted_neighbors[i] = others

    pm25_vals = result["pm25"].to_numpy(dtype=np.float64, copy=True)
    imputed_count = 0
    skipped_count = 0
    obs_used: list[int] = []

    # Process only timestamps that have at least one missing pm25 value
    missing_timestamps = result.loc[missing_mask, "timestamp"].unique()
    grouped_idx = result.groupby("timestamp", sort=False).groups

    for ts in missing_timestamps:
        row_indices = result.index.get_indexer(grouped_idx[ts])
        # Map sensor_idx -> observed pm25 at this timestamp
        avail_vals: dict[int, float] = {}
        missing_rows: list[tuple[int, int]] = []  # (row_pos, sensor_idx)

        for rpos in row_indices:
            sid = str(result["sensor_id"].iloc[rpos])
            if sid not in sensor_to_idx:
                continue
            sidx = sensor_to_idx[sid]
            val = pm25_vals[rpos]
            if np.isnan(val):
                missing_rows.append((rpos, sidx))
            else:
                avail_vals[sidx] = float(val)

        for rpos, target_sidx in missing_rows:
            candidates = [j for j in sorted_neighbors[target_sidx] if j in avail_vals]
            chosen = candidates[:k]
            if len(chosen) < min_neighbors:
                skipped_count += 1
                continue

            dists = np.array([dist_matrix[target_sidx, j] for j in chosen], dtype=np.float64)
            vals = np.array([avail_vals[j] for j in chosen], dtype=np.float64)

            if weighting == "uniform":
                estimate = float(np.mean(vals))
            else:
                zero_mask = dists <= 0.0
                if zero_mask.any() and zero_policy == "exact_mean":
                    estimate = float(np.mean(vals[zero_mask]))
                else:
                    eff_dists = np.maximum(dists, eps_km)
                    weights = 1.0 / (eff_dists ** power)
                    estimate = float(np.sum(weights * vals) / np.sum(weights))

            pm25_vals[rpos] = estimate
            imputed_count += 1
            obs_used.append(len(chosen))

    result["pm25"] = pm25_vals
    return result, {
        "method": "knn",
        "k": k,
        "weighting": weighting,
        "power": power,
        "zero_distance_policy": zero_policy,
        "min_neighbors": min_neighbors,
        "imputed_count": imputed_count,
        "skipped_insufficient_neighbors": skipped_count,
        "observations_used_per_imputed_row": obs_used,
    }
