"""Ordinary Kriging spatial imputation for missing PM2.5 observations (Member 2)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import linalg, optimize


def project_coordinates(
    lats: np.ndarray,
    lons: np.ndarray,
    *,
    projection: str = "local_tangent_km",
) -> tuple[np.ndarray, np.ndarray]:
    """Project geographic coordinates to local metric tangent-plane (km) or degrees."""
    if projection == "local_tangent_km":
        lat0 = float(np.mean(lats))
        lon0 = float(np.mean(lons))
        x_km = (lons - lon0) * 111.320 * np.cos(np.radians(lat0))
        y_km = (lats - lat0) * 110.574
        return x_km, y_km
    if projection == "latlon_deg":
        return lons.astype(np.float64), lats.astype(np.float64)
    raise ValueError(
        f"Unsupported Kriging projection={projection!r}; "
        "expected 'local_tangent_km' or 'latlon_deg'."
    )


def evaluate_variogram(
    h: np.ndarray,
    nugget: float,
    partial_sill: float,
    range_param: float,
    model: str,
) -> np.ndarray:
    """Evaluate parametric semivariogram gamma(h) with gamma(0) = 0."""
    h_arr = np.asarray(h, dtype=np.float64)
    gamma = np.zeros_like(h_arr, dtype=np.float64)
    pos = h_arr > 0.0
    hp = h_arr[pos]
    r = max(float(range_param), 1.0e-6)

    if model == "spherical":
        ratio = hp / r
        vals = np.where(
            hp <= r,
            nugget + partial_sill * (1.5 * ratio - 0.5 * (ratio**3)),
            nugget + partial_sill,
        )
    elif model == "exponential":
        vals = nugget + partial_sill * (1.0 - np.exp(-3.0 * hp / r))
    elif model == "gaussian":
        vals = nugget + partial_sill * (1.0 - np.exp(-3.0 * ((hp / r) ** 2)))
    else:
        raise ValueError(
            f"Unsupported variogram_model={model!r}; "
            "expected 'spherical', 'exponential', or 'gaussian'."
        )

    gamma[pos] = vals
    return gamma


def fit_empirical_variogram(
    dists: np.ndarray,
    semivariances: np.ndarray,
    *,
    model: str = "spherical",
    n_lags: int = 8,
) -> tuple[float, float, float]:
    """Fit (nugget, partial_sill, range_param) to empirical semivariance pairs."""
    valid = np.isfinite(dists) & np.isfinite(semivariances) & (dists > 0.0)
    if int(valid.sum()) < 3:
        fallback_sill = max(float(np.nanmean(semivariances)) if len(semivariances) else 1.0, 1.0e-3)
        fallback_range = max(float(np.nanmax(dists)) * 0.6 if len(dists) else 10.0, 1.0)
        return 0.05 * fallback_sill, 0.95 * fallback_sill, fallback_range

    d = dists[valid]
    sv = semivariances[valid]
    d_max = float(np.max(d))
    sill_init = max(float(np.mean(sv)), 1.0e-3)

    # Bin into lag intervals for stable OLS fitting
    edges = np.linspace(0.0, d_max * 1.0001, max(3, int(n_lags)) + 1)
    lag_h: list[float] = []
    lag_g: list[float] = []
    for i in range(len(edges) - 1):
        in_bin = (d > edges[i]) & (d <= edges[i + 1])
        if in_bin.any():
            lag_h.append(float(np.mean(d[in_bin])))
            lag_g.append(float(np.mean(sv[in_bin])))

    if len(lag_h) < 3:
        return 0.05 * sill_init, 0.95 * sill_init, max(d_max * 0.6, 1.0e-3)

    h_arr = np.asarray(lag_h, dtype=np.float64)
    g_arr = np.asarray(lag_g, dtype=np.float64)
    x0 = np.array([0.05 * sill_init, 0.95 * sill_init, max(d_max * 0.6, 1.0e-3)], dtype=np.float64)
    lower = np.array([0.0, 1.0e-6, 1.0e-4], dtype=np.float64)
    upper = np.array([max(sill_init * 5.0, 1.0), max(sill_init * 10.0, 10.0), max(d_max * 5.0, 10.0)], dtype=np.float64)
    x0 = np.clip(x0, lower + 1.0e-7, upper - 1.0e-7)

    try:
        res = optimize.least_squares(
            lambda p: evaluate_variogram(h_arr, p[0], p[1], p[2], model) - g_arr,
            x0=x0,
            bounds=(lower, upper),
            max_nfev=150,
        )
        nugget, partial_sill, range_param = (float(res.x[0]), float(res.x[1]), float(res.x[2]))
    except Exception:
        nugget, partial_sill, range_param = float(x0[0]), float(x0[1]), float(x0[2])

    return nugget, max(partial_sill, 1.0e-6), max(range_param, 1.0e-4)


def _solve_ordinary_kriging(
    obs_xy: np.ndarray,
    obs_z: np.ndarray,
    target_xy: np.ndarray,
    *,
    nugget: float,
    partial_sill: float,
    range_param: float,
    model: str,
    regularization: float,
) -> float:
    """Solve Ordinary Kriging system for a single target location."""
    n = len(obs_z)
    if n == 1:
        return float(obs_z[0])

    d_obs = np.sqrt(((obs_xy[:, None, :] - obs_xy[None, :, :]) ** 2).sum(axis=-1))
    d_target = np.sqrt(((obs_xy - target_xy[None, :]) ** 2).sum(axis=-1))

    total_sill = nugget + partial_sill
    c_obs = total_sill - evaluate_variogram(d_obs, nugget, partial_sill, range_param, model)
    c_obs[np.diag_indices(n)] = total_sill + regularization
    c_target = total_sill - evaluate_variogram(d_target, nugget, partial_sill, range_param, model)

    mat = np.zeros((n + 1, n + 1), dtype=np.float64)
    mat[:n, :n] = c_obs
    mat[:n, n] = 1.0
    mat[n, :n] = 1.0

    rhs = np.empty(n + 1, dtype=np.float64)
    rhs[:n] = c_target
    rhs[n] = 1.0

    try:
        sol = linalg.solve(mat, rhs, assume_a="sym")
    except Exception:
        sol, _, _, _ = np.linalg.lstsq(mat, rhs, rcond=None)

    weights = sol[:n]
    return float(np.dot(weights, obs_z))


def _extract_kriging_cfg(config: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(config, dict):
        return {}
    if "missingness" in config and isinstance(config["missingness"], dict):
        imp = config["missingness"].get("imputation", {})
        if isinstance(imp, dict) and "kriging" in imp:
            return dict(imp["kriging"])
    if "imputation" in config and isinstance(config["imputation"], dict):
        return dict(config["imputation"].get("kriging", {}))
    if "kriging" in config and isinstance(config["kriging"], dict):
        return dict(config["kriging"])
    return dict(config)


def impute_kriging(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Impute missing PM2.5 using spatial Ordinary Kriging per timestamp."""
    krig_cfg = _extract_kriging_cfg(config)
    variogram_model = str(krig_cfg.get("variogram_model", "spherical"))
    variogram_fitting = str(krig_cfg.get("variogram_fitting", "pooled_empirical_ols"))
    projection = str(krig_cfg.get("projection", "local_tangent_km"))
    neighborhood = str(krig_cfg.get("neighborhood", "all"))
    max_neighbors = krig_cfg.get("max_neighbors")
    min_observations = int(krig_cfg.get("min_observations", 3))
    n_lags = int(krig_cfg.get("variogram_n_lags", 8))
    regularization = float(krig_cfg.get("regularization", 1.0e-6))
    clip_non_negative = bool(krig_cfg.get("clip_non_negative", True))

    if min_observations < 2:
        raise ValueError(f"min_observations must be >= 2 for Kriging, got {min_observations}.")
    if variogram_fitting not in ("pooled_empirical_ols", "per_timestamp_ols"):
        raise ValueError(
            f"Unsupported variogram_fitting={variogram_fitting!r}; "
            "expected 'pooled_empirical_ols' or 'per_timestamp_ols'."
        )

    result = df.copy(deep=True)
    missing_mask = result["pm25"].isna()
    if not missing_mask.any():
        return result, {
            "method": "kriging",
            "variogram_model": variogram_model,
            "variogram_fitting": variogram_fitting,
            "projection": projection,
            "min_observations": min_observations,
            "imputed_count": 0,
            "skipped_insufficient_observations": 0,
            "observations_used_per_imputed_row": [],
        }

    sensor_coords = (
        result.groupby("sensor_id", sort=True)[["latitude", "longitude"]]
        .first()
        .dropna()
    )
    sensor_ids = sorted(sensor_coords.index.astype(str).tolist())
    sensor_to_idx = {sid: i for i, sid in enumerate(sensor_ids)}

    lats = sensor_coords.loc[sensor_ids, "latitude"].to_numpy(dtype=np.float64)
    lons = sensor_coords.loc[sensor_ids, "longitude"].to_numpy(dtype=np.float64)
    xs, ys = project_coordinates(lats, lons, projection=projection)
    xy = np.column_stack([xs, ys])
    pair_dist = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=-1))

    # Fit pooled empirical variogram across all observed timestamps
    pooled_dists: list[np.ndarray] = []
    pooled_sv: list[np.ndarray] = []
    grouped_idx = result.groupby("timestamp", sort=False).groups
    pm25_vals = result["pm25"].to_numpy(dtype=np.float64, copy=True)

    for ts, row_idx in grouped_idx.items():
        rpos_arr = result.index.get_indexer(row_idx)
        s_indices: list[int] = []
        z_vals: list[float] = []
        for rpos in rpos_arr:
            val = pm25_vals[rpos]
            if not np.isnan(val):
                sid = str(result["sensor_id"].iloc[rpos])
                if sid in sensor_to_idx:
                    s_indices.append(sensor_to_idx[sid])
                    z_vals.append(float(val))
        if len(s_indices) >= 2:
            idx_arr = np.asarray(s_indices, dtype=np.int64)
            z_arr = np.asarray(z_vals, dtype=np.float64)
            tri_i, tri_j = np.triu_indices(len(idx_arr), k=1)
            pooled_dists.append(pair_dist[idx_arr[tri_i], idx_arr[tri_j]])
            pooled_sv.append(0.5 * ((z_arr[tri_i] - z_arr[tri_j]) ** 2))

    if pooled_dists:
        all_d = np.concatenate(pooled_dists)
        all_sv = np.concatenate(pooled_sv)
        pooled_params = fit_empirical_variogram(
            all_d, all_sv, model=variogram_model, n_lags=n_lags
        )
    else:
        pooled_params = (0.05, 0.95, 10.0)

    imputed_count = 0
    skipped_count = 0
    obs_used: list[int] = []
    missing_timestamps = result.loc[missing_mask, "timestamp"].unique()

    for ts in missing_timestamps:
        rpos_arr = result.index.get_indexer(grouped_idx[ts])
        avail_sidx: list[int] = []
        avail_z: list[float] = []
        missing_rows: list[tuple[int, int]] = []

        for rpos in rpos_arr:
            sid = str(result["sensor_id"].iloc[rpos])
            if sid not in sensor_to_idx:
                continue
            sidx = sensor_to_idx[sid]
            val = pm25_vals[rpos]
            if np.isnan(val):
                missing_rows.append((rpos, sidx))
            else:
                avail_sidx.append(sidx)
                avail_z.append(float(val))

        if len(avail_sidx) < min_observations:
            skipped_count += len(missing_rows)
            continue

        avail_sidx_arr = np.asarray(avail_sidx, dtype=np.int64)
        avail_z_arr = np.asarray(avail_z, dtype=np.float64)

        if variogram_fitting == "per_timestamp_ols":
            if len(avail_sidx_arr) < 3:
                skipped_count += len(missing_rows)
                continue
            tri_i, tri_j = np.triu_indices(len(avail_sidx_arr), k=1)
            ts_d = pair_dist[avail_sidx_arr[tri_i], avail_sidx_arr[tri_j]]
            ts_sv = 0.5 * ((avail_z_arr[tri_i] - avail_z_arr[tri_j]) ** 2)
            nugget, partial_sill, range_param = fit_empirical_variogram(
                ts_d, ts_sv, model=variogram_model, n_lags=n_lags
            )
        else:
            nugget, partial_sill, range_param = pooled_params

        for rpos, target_sidx in missing_rows:
            use_idx = avail_sidx_arr
            use_z = avail_z_arr
            if neighborhood != "all" and max_neighbors is not None and len(use_idx) > int(max_neighbors):
                d_to_target = pair_dist[target_sidx, use_idx]
                nearest_order = np.argsort(d_to_target, kind="mergesort")[: int(max_neighbors)]
                use_idx = use_idx[nearest_order]
                use_z = use_z[nearest_order]

            est = _solve_ordinary_kriging(
                xy[use_idx],
                use_z,
                xy[target_sidx],
                nugget=nugget,
                partial_sill=partial_sill,
                range_param=range_param,
                model=variogram_model,
                regularization=regularization,
            )
            if clip_non_negative:
                est = max(0.0, est)
            pm25_vals[rpos] = est
            imputed_count += 1
            obs_used.append(len(use_idx))

    result["pm25"] = pm25_vals
    return result, {
        "method": "kriging",
        "variogram_model": variogram_model,
        "variogram_fitting": variogram_fitting,
        "projection": projection,
        "pooled_variogram_params": {
            "nugget": round(pooled_params[0], 6),
            "partial_sill": round(pooled_params[1], 6),
            "range": round(pooled_params[2], 6),
        },
        "min_observations": min_observations,
        "imputed_count": imputed_count,
        "skipped_insufficient_observations": skipped_count,
        "observations_used_per_imputed_row": obs_used,
    }
