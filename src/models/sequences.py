"""Shared causal sequence builder for Member 4 deep-learning models.

Implements the Section 8 contract interface:
    build_sequences(df, lookback=24, horizon=1, config=None, *, mask=None) -> (X, y, metadata)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from src.common.schema import validate_processed_data
from src.missingness.masks import MaskValidationError, validate_mask_alignment


DEFAULT_SEQUENCE_FEATURES: tuple[str, ...] = (
    "pm25",
    "temperature_c",
    "relative_humidity_pct",
    "wind_speed_mps",
    "wind_direction_deg",
    "latitude",
    "longitude",
    "altitude_m",
)

METEOROLOGICAL_FEATURES: tuple[str, ...] = (
    "temperature_c",
    "relative_humidity_pct",
    "wind_speed_mps",
    "wind_direction_deg",
)

METADATA_COLUMNS: tuple[str, ...] = (
    "sensor_id",
    "aqms_id",
    "window_start_timestamp",
    "timestamp",
    "target_timestamp",
    "pm25_observed",
)

VALID_MET_NAN_POLICIES: tuple[str, ...] = ("drop", "ffill")


def _extract_sequence_cfg(config: dict[str, Any] | None) -> dict[str, Any]:
    """Extract sequence configuration block from merged or direct config dicts."""
    if not isinstance(config, dict):
        return {}
    if "models" in config and isinstance(config["models"], dict):
        seq = config["models"].get("sequence")
        if isinstance(seq, dict):
            return dict(seq)
    if "sequence" in config and isinstance(config["sequence"], dict):
        return dict(config["sequence"])
    return dict(config)


def _extract_frequency(config: dict[str, Any] | None) -> str:
    """Resolve hourly step frequency from config (default: '1h')."""
    if isinstance(config, dict):
        data_cfg = config.get("data")
        if isinstance(data_cfg, dict) and data_cfg.get("frequency"):
            return str(data_cfg["frequency"])
        if config.get("frequency"):
            return str(config["frequency"])
    return "1h"


def _resolve_feature_columns(
    df: pd.DataFrame,
    seq_cfg: dict[str, Any],
) -> tuple[str, ...]:
    """Validate and return ordered input feature column names."""
    raw_features = seq_cfg.get("features", DEFAULT_SEQUENCE_FEATURES)
    if not isinstance(raw_features, (list, tuple)) or len(raw_features) == 0:
        raise ValueError("sequence.features must be a non-empty list or tuple of column names.")
    features = tuple(str(col) for col in raw_features)
    missing = [col for col in features if col not in df.columns]
    if missing:
        raise ValueError(f"Configured sequence features missing from DataFrame: {missing}")
    return features


def _align_mask_to_df(df: pd.DataFrame, mask: pd.DataFrame) -> pd.Series:
    """Validate and align an artificial missingness mask to ``df`` without guessing.

    - When ``len(mask) == len(df)``, delegates directly to
      ``validate_mask_alignment`` (strict index, sensor_id, timestamp, and
      observed-only checks).
    - When ``len(df) < len(mask)`` (for example, after no-imputation row
      deletion), validates mask integrity and aligns strictly by unique
      ``(sensor_id, timestamp)`` keys, rejecting any missing keys or invalid
      entries.
    """
    if not isinstance(mask, pd.DataFrame):
        raise MaskValidationError(f"mask must be a DataFrame, got {type(mask).__name__}.")

    required = ("timestamp", "sensor_id", "artificially_masked")
    missing_cols = [col for col in required if col not in mask.columns]
    if missing_cols:
        raise MaskValidationError(f"Mask missing required columns: {missing_cols}")

    if (
        not pd.api.types.is_bool_dtype(mask["artificially_masked"])
        or mask["artificially_masked"].isna().any()
    ):
        raise MaskValidationError(
            "Mask column 'artificially_masked' must be non-null boolean."
        )

    if len(mask) == len(df):
        validate_mask_alignment(df, mask)
        return mask["artificially_masked"].astype(bool)

    if len(mask) < len(df):
        raise MaskValidationError(
            f"Mask has fewer rows ({len(mask)}) than dataset ({len(df)}); cannot align safely."
        )

    if mask["sensor_id"].isna().any() or mask["timestamp"].isna().any():
        raise MaskValidationError("Mask 'sensor_id' and 'timestamp' must not contain nulls.")

    if not pd.api.types.is_datetime64_any_dtype(mask["timestamp"]):
        raise MaskValidationError("Mask column 'timestamp' must have a datetime64 dtype.")

    if mask["timestamp"].dtype != df["timestamp"].dtype:
        raise MaskValidationError(
            f"Mask 'timestamp' dtype ({mask['timestamp'].dtype}) does not match "
            f"dataset dtype ({df['timestamp'].dtype})."
        )

    if mask.duplicated(subset=["sensor_id", "timestamp"]).any():
        raise MaskValidationError("Mask contains duplicate (sensor_id, timestamp) pairs.")

    if df.empty:
        return pd.Series([], index=df.index, dtype=bool)

    mask_lookup = pd.Series(
        mask["artificially_masked"].to_numpy(dtype=bool, copy=False),
        index=pd.MultiIndex.from_arrays(
            [mask["sensor_id"].astype("string"), mask["timestamp"]],
            names=["sensor_id", "timestamp"],
        ),
    )
    df_keys = pd.MultiIndex.from_arrays(
        [df["sensor_id"].astype("string"), df["timestamp"]],
        names=["sensor_id", "timestamp"],
    )
    aligned = mask_lookup.reindex(df_keys)
    if aligned.isna().any():
        missing_count = int(aligned.isna().sum())
        raise MaskValidationError(
            f"Mask is missing {missing_count} (sensor_id, timestamp) rows present in dataset."
        )

    aligned_bool = pd.Series(aligned.to_numpy(dtype=bool), index=df.index, dtype=bool)
    invalid_targets = (~df["pm25_observed"].to_numpy(dtype=bool)) & aligned_bool.to_numpy(
        dtype=bool
    )
    if invalid_targets.any():
        count = int(invalid_targets.sum())
        raise MaskValidationError(
            f"Mask attempts to artificially hide {count} originally missing PM2.5 rows."
        )
    return aligned_bool


def _empty_result(
    lookback: int,
    n_features: int,
    timestamp_dtype: Any,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Return correctly typed empty arrays and metadata when zero windows are valid."""
    empty_x = np.empty((0, lookback, n_features), dtype=np.float32)
    empty_y = np.empty((0,), dtype=np.float32)
    empty_meta = pd.DataFrame(
        {
            "sensor_id": pd.Series([], dtype="string"),
            "aqms_id": pd.Series([], dtype="string"),
            "window_start_timestamp": pd.Series([], dtype=timestamp_dtype),
            "timestamp": pd.Series([], dtype=timestamp_dtype),
            "target_timestamp": pd.Series([], dtype=timestamp_dtype),
            "pm25_observed": pd.Series([], dtype=bool),
        }
    )
    return empty_x, empty_y, empty_meta


WATERFALL_DROP_PRECEDENCE: tuple[str, ...] = (
    "dropped_broken_continuity_raw_gap",
    "dropped_broken_continuity_dropped_rows",
    "dropped_target_originally_missing",
    "dropped_target_artificially_masked",
    "dropped_lookback_pm25_nan",
    "dropped_lookback_meteorology_nan",
)


def _causal_ffill_columns(grid: np.ndarray, col_indices: list[int]) -> None:
    """Forward-fill specified columns in-place strictly along increasing time."""
    if not col_indices or grid.shape[0] <= 1:
        return
    for col_idx in col_indices:
        col = grid[:, col_idx]
        last_val = np.nan
        for t in range(len(col)):
            val = col[t]
            if np.isfinite(val):
                last_val = val
            elif np.isfinite(last_val):
                col[t] = last_val


def _compute_window_gate_masks(
    *,
    row_present: np.ndarray,
    feat_grid: np.ndarray,
    pm25_grid: np.ndarray,
    obs_grid: np.ndarray,
    masked_grid: np.ndarray | None,
    lookback: int,
    horizon: int,
) -> dict[str, np.ndarray]:
    """Compute per-window boolean retention gates using the shared causal filtering rules."""
    n_cand = len(row_present) - lookback - horizon + 1
    tgt_offset = lookback + horizon - 1

    win_present = sliding_window_view(row_present, lookback)[:n_cand]
    tgt_present = row_present[tgt_offset:]
    contiguity_ok = win_present.all(axis=1) & tgt_present

    win_pm25 = sliding_window_view(pm25_grid, lookback)[:n_cand]
    hist_pm25_ok = np.isfinite(win_pm25).all(axis=1)

    # sliding_window_view over axis=0 yields (n_windows, n_features, lookback); transpose to (n_windows, lookback, n_features)
    win_feats = sliding_window_view(feat_grid, lookback, axis=0)[:n_cand].transpose(0, 2, 1)
    feats_ok = np.isfinite(win_feats).all(axis=(1, 2))

    tgt_pm25 = pm25_grid[tgt_offset:]
    tgt_obs = obs_grid[tgt_offset:]
    tgt_ok = tgt_obs & np.isfinite(tgt_pm25)

    valid = contiguity_ok & hist_pm25_ok & feats_ok & tgt_ok
    if masked_grid is not None:
        tgt_masked = masked_grid[tgt_offset:]
        valid = valid & (~tgt_masked)
    else:
        tgt_masked = np.zeros(n_cand, dtype=bool)

    return {
        "win_present": win_present,
        "tgt_present": tgt_present,
        "contiguity_ok": contiguity_ok,
        "win_pm25": win_pm25,
        "hist_pm25_ok": hist_pm25_ok,
        "win_feats": win_feats,
        "feats_ok": feats_ok,
        "tgt_pm25": tgt_pm25,
        "tgt_obs": tgt_obs,
        "tgt_ok": tgt_ok,
        "tgt_masked": tgt_masked,
        "valid": valid,
    }


def _populate_sensor_grid(
    sensor_df: pd.DataFrame,
    *,
    t0: pd.Timestamp,
    grid_len: int,
    step: pd.Timedelta,
    feature_cols: tuple[str, ...],
    met_feature_indices: list[int],
    met_nan_policy: str,
    aligned_mask: pd.Series | None = None,
) -> dict[str, np.ndarray]:
    """Project sorted sensor rows onto an integer-offset hourly grid."""
    n_features = len(feature_cols)
    row_present = np.zeros(grid_len, dtype=bool)
    feat_grid = np.full((grid_len, n_features), np.nan, dtype=np.float64)
    pm25_grid = np.full(grid_len, np.nan, dtype=np.float64)
    obs_grid = np.zeros(grid_len, dtype=bool)
    aqms_grid = np.full(grid_len, "", dtype=object)
    masked_grid = np.zeros(grid_len, dtype=bool) if aligned_mask is not None else None

    if not sensor_df.empty:
        deltas = sensor_df["timestamp"] - t0
        if (deltas < pd.Timedelta(0)).any() or (deltas % step != pd.Timedelta(0)).any():
            sid = str(sensor_df["sensor_id"].iloc[0])
            raise ValueError(
                f"Timestamps for sensor '{sid}' are not aligned to {step} grid intervals."
            )
        offsets = (deltas // step).to_numpy(dtype=np.int64)
        if (offsets >= grid_len).any():
            sid = str(sensor_df["sensor_id"].iloc[0])
            raise ValueError(
                f"Timestamps for sensor '{sid}' exceed the expected raw study interval."
            )
        row_present[offsets] = True
        feat_grid[offsets, :] = sensor_df[list(feature_cols)].to_numpy(dtype=np.float64, copy=False)
        if met_nan_policy == "ffill":
            _causal_ffill_columns(feat_grid, met_feature_indices)
        pm25_grid[offsets] = sensor_df["pm25"].to_numpy(dtype=np.float64, copy=False)
        obs_grid[offsets] = sensor_df["pm25_observed"].to_numpy(dtype=bool, copy=False)
        aqms_grid[offsets] = sensor_df["aqms_id"].astype(str).to_numpy()
        if aligned_mask is not None and masked_grid is not None:
            masked_grid[offsets] = aligned_mask.loc[sensor_df.index].to_numpy(dtype=bool, copy=False)

    return {
        "row_present": row_present,
        "feat_grid": feat_grid,
        "pm25_grid": pm25_grid,
        "obs_grid": obs_grid,
        "aqms_grid": aqms_grid,
        "masked_grid": masked_grid,
    }


def summarize_sequence_retention(
    raw_df: pd.DataFrame,
    imputed_df: pd.DataFrame,
    lookback: int = 24,
    horizon: int = 1,
    config: dict[str, Any] | None = None,
    *,
    mask: pd.DataFrame | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute per-sensor sequence retention and data-loss attribution across all raw sensors.

    Shares the exact window gating rules with ``build_sequences`` and evaluates every
    sensor present in ``raw_df``, including sensors with zero surviving rows or zero
    valid sequences.

    Mutually exclusive waterfall precedence (counts sum strictly to
    ``candidate_windows - valid_sequences``):
    1. ``dropped_broken_continuity_raw_gap``
    2. ``dropped_broken_continuity_dropped_rows``
    3. ``dropped_target_originally_missing``
    4. ``dropped_target_artificially_masked``
    5. ``dropped_lookback_pm25_nan``
    6. ``dropped_lookback_meteorology_nan``
    """
    if isinstance(lookback, bool) or not isinstance(lookback, (int, np.integer)) or int(lookback) < 1:
        raise ValueError(f"lookback must be a positive integer, got {lookback!r}.")
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or int(horizon) < 1:
        raise ValueError(f"horizon must be a positive integer, got {horizon!r}.")
    lookback_i = int(lookback)
    horizon_i = int(horizon)

    validate_processed_data(raw_df, stage="raw", allow_extra_columns=True, allow_empty=True)
    validate_processed_data(imputed_df, stage="imputed", allow_extra_columns=True, allow_empty=True)

    seq_cfg = _extract_sequence_cfg(config)
    feature_cols = _resolve_feature_columns(imputed_df, seq_cfg)
    met_nan_policy = str(seq_cfg.get("met_nan_policy", "drop"))
    if met_nan_policy not in VALID_MET_NAN_POLICIES:
        raise ValueError(
            f"Unsupported met_nan_policy={met_nan_policy!r}; expected one of {VALID_MET_NAN_POLICIES}."
        )
    freq = _extract_frequency(config)
    step = pd.Timedelta(freq)
    if step <= pd.Timedelta(0):
        raise ValueError(f"Sequence frequency must be positive, got {freq!r}.")

    raw_mask = _align_mask_to_df(raw_df, mask) if mask is not None else None
    if raw_df.empty:
        return {}

    met_feature_indices = [idx for idx, col in enumerate(feature_cols) if col in METEOROLOGICAL_FEATURES]
    non_pm25_indices = [idx for idx, col in enumerate(feature_cols) if col != "pm25"]
    work_cols = ["timestamp", "sensor_id", "aqms_id", "pm25", "pm25_observed"] + [
        c for c in feature_cols if c != "pm25"
    ]
    unique_work_cols = list(dict.fromkeys(work_cols))

    raw_sids = raw_df["sensor_id"].astype("string")
    imp_sids = imputed_df["sensor_id"].astype("string")
    tgt_offset = lookback_i + horizon_i - 1

    summary: dict[str, dict[str, Any]] = {}
    for sensor_id in sorted(raw_sids.unique().tolist()):
        raw_s = raw_df.loc[raw_sids == sensor_id, unique_work_cols].sort_values("timestamp", kind="mergesort")
        imp_s = (
            imputed_df.loc[imp_sids == sensor_id, unique_work_cols].sort_values("timestamp", kind="mergesort")
            if not imputed_df.empty
            else imputed_df.iloc[0:0]
        )

        raw_rows = int(len(raw_s))
        orig_obs = int(raw_s["pm25_observed"].sum())
        orig_missing = raw_rows - orig_obs
        art_masked = int(raw_mask.loc[raw_s.index].sum()) if raw_mask is not None else 0
        imp_rows = int(len(imp_s))

        t0 = raw_s["timestamp"].iloc[0]
        t_max = raw_s["timestamp"].iloc[-1]
        if ((raw_s["timestamp"] - t0) % step != pd.Timedelta(0)).any():
            raise ValueError(f"Timestamps for sensor '{sensor_id}' are not aligned to {freq} intervals.")

        grid_len = int((t_max - t0) // step) + 1
        min_required_len = lookback_i + horizon_i
        if grid_len < min_required_len:
            candidate_windows = 0
            insufficient_horizon = True
            valid_sequences = 0
            retained_pct: float | None = None
            marginal = {
                "broken_hourly_continuity_raw_gap": 0,
                "broken_hourly_continuity_dropped_rows": 0,
                "target_originally_missing_pm25": 0,
                "target_artificially_masked": 0,
                "lookback_pm25_nan": 0,
                "lookback_meteorology_nan": 0,
            }
            waterfall = {k: 0 for k in WATERFALL_DROP_PRECEDENCE}
        else:
            insufficient_horizon = False
            raw_grid = _populate_sensor_grid(
                raw_s,
                t0=t0,
                grid_len=grid_len,
                step=step,
                feature_cols=feature_cols,
                met_feature_indices=met_feature_indices,
                met_nan_policy="drop",
                aligned_mask=raw_mask,
            )
            imp_grid = _populate_sensor_grid(
                imp_s,
                t0=t0,
                grid_len=grid_len,
                step=step,
                feature_cols=feature_cols,
                met_feature_indices=met_feature_indices,
                met_nan_policy=met_nan_policy,
                aligned_mask=None,
            )

            gates = _compute_window_gate_masks(
                row_present=imp_grid["row_present"],
                feat_grid=imp_grid["feat_grid"],
                pm25_grid=imp_grid["pm25_grid"],
                obs_grid=imp_grid["obs_grid"],
                masked_grid=raw_grid["masked_grid"],
                lookback=lookback_i,
                horizon=horizon_i,
            )
            n_cand = len(gates["valid"])
            candidate_windows = int(n_cand)

            raw_row_present = raw_grid["row_present"]
            raw_win_present = (
                sliding_window_view(raw_row_present, lookback_i)[:n_cand].all(axis=1)
                & raw_row_present[tgt_offset:]
            )
            imp_win_present = gates["contiguity_ok"]

            raw_tgt_present = raw_row_present[tgt_offset:]
            raw_tgt_obs = raw_grid["obs_grid"][tgt_offset:]
            raw_tgt_masked = (
                raw_grid["masked_grid"][tgt_offset:]
                if raw_grid["masked_grid"] is not None
                else np.zeros(n_cand, dtype=bool)
            )

            # Evaluate marginal NaN causes strictly over present imputed lookback slots
            imp_win_slot_present = gates["win_present"]
            hist_pm25_slot_bad = imp_win_slot_present & (~np.isfinite(gates["win_pm25"]))
            hist_pm25_bad = hist_pm25_slot_bad.any(axis=1)

            if non_pm25_indices:
                met_feats_win = gates["win_feats"][:, :, non_pm25_indices]
                met_slot_bad = imp_win_slot_present[:, :, None] & (~np.isfinite(met_feats_win))
                met_nan_bad = met_slot_bad.any(axis=(1, 2))
            else:
                met_nan_bad = np.zeros(n_cand, dtype=bool)

            marginal = {
                "broken_hourly_continuity_raw_gap": int((~raw_win_present).sum()),
                "broken_hourly_continuity_dropped_rows": int((raw_win_present & (~imp_win_present)).sum()),
                "target_originally_missing_pm25": int((raw_tgt_present & (~raw_tgt_obs)).sum()),
                "target_artificially_masked": int((raw_tgt_present & raw_tgt_obs & raw_tgt_masked).sum()),
                "lookback_pm25_nan": int(hist_pm25_bad.sum()),
                "lookback_meteorology_nan": int(met_nan_bad.sum()),
            }

            # Mutually exclusive sequential waterfall matching exact retention gates
            rem = np.ones(n_cand, dtype=bool)
            d_raw_gap = rem & (~raw_win_present)
            rem = rem & (~d_raw_gap)

            d_dropped_rows = rem & (~imp_win_present)
            rem = rem & (~d_dropped_rows)

            d_orig_missing = rem & (~gates["tgt_obs"])
            rem = rem & (~d_orig_missing)

            d_art_masked = rem & gates["tgt_masked"]
            rem = rem & (~d_art_masked)

            # Defensive catch if an unmasked originally-observed target still has non-finite pm25
            d_tgt_nonfinite = rem & (~gates["tgt_ok"])
            if d_tgt_nonfinite.any():
                d_orig_missing = d_orig_missing | d_tgt_nonfinite
                rem = rem & (~d_tgt_nonfinite)

            d_pm25_nan = rem & (~gates["hist_pm25_ok"])
            rem = rem & (~d_pm25_nan)

            d_met_nan = rem & (~gates["feats_ok"])
            rem = rem & (~d_met_nan)

            if not np.array_equal(rem, gates["valid"]):
                raise AssertionError(
                    f"Retention waterfall mismatch for sensor '{sensor_id}'."
                )

            waterfall = {
                "dropped_broken_continuity_raw_gap": int(d_raw_gap.sum()),
                "dropped_broken_continuity_dropped_rows": int(d_dropped_rows.sum()),
                "dropped_target_originally_missing": int(d_orig_missing.sum()),
                "dropped_target_artificially_masked": int(d_art_masked.sum()),
                "dropped_lookback_pm25_nan": int(d_pm25_nan.sum()),
                "dropped_lookback_meteorology_nan": int(d_met_nan.sum()),
            }
            valid_sequences = int(gates["valid"].sum())
            retained_pct = round(100.0 * valid_sequences / candidate_windows, 2) if candidate_windows > 0 else None

        summary[str(sensor_id)] = {
            "raw_rows": raw_rows,
            "originally_observed_pm25_rows": orig_obs,
            "originally_missing_pm25_rows": orig_missing,
            "artificially_masked_rows": art_masked,
            "imputed_rows_present": imp_rows,
            "candidate_windows": candidate_windows,
            "valid_sequences": valid_sequences,
            "retained_sequence_pct": retained_pct,
            "insufficient_lookback_or_horizon": insufficient_horizon,
            "loss_causes_marginal": marginal,
            "loss_waterfall_exclusive": waterfall,
            "waterfall_precedence": list(WATERFALL_DROP_PRECEDENCE),
        }

    return summary


def build_sequences(
    df: pd.DataFrame,
    lookback: int = 24,
    horizon: int = 1,
    config: dict[str, Any] | None = None,
    *,
    mask: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build causal per-sensor sliding windows with strict hourly continuity.

    Parameters
    ----------
    df:
        Canonical DataFrame (raw, masked, or imputed stage). Never mutated.
    lookback:
        Number of consecutive hourly steps in each input window (default: 24).
    horizon:
        Forecast lead in hours after the window end timestamp (default: 1).
    config:
        Optional configuration dictionary. Reads ``models.sequence`` (or
        ``sequence``) for ``features`` and ``met_nan_policy``, and ``data.frequency``.
    mask:
        Optional Member 2 artificial missingness mask DataFrame. When supplied,
        artificially masked target rows are excluded so imputed values never
        become prediction targets.
    """
    if isinstance(lookback, bool) or not isinstance(lookback, (int, np.integer)) or int(lookback) < 1:
        raise ValueError(f"lookback must be a positive integer, got {lookback!r}.")
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or int(horizon) < 1:
        raise ValueError(f"horizon must be a positive integer, got {horizon!r}.")
    lookback_i = int(lookback)
    horizon_i = int(horizon)

    validate_processed_data(df, stage="imputed", allow_extra_columns=True, allow_empty=True)

    seq_cfg = _extract_sequence_cfg(config)
    feature_cols = _resolve_feature_columns(df, seq_cfg)
    n_features = len(feature_cols)

    met_nan_policy = str(seq_cfg.get("met_nan_policy", "drop"))
    if met_nan_policy not in VALID_MET_NAN_POLICIES:
        raise ValueError(
            f"Unsupported met_nan_policy={met_nan_policy!r}; "
            f"expected one of {VALID_MET_NAN_POLICIES}."
        )

    freq = _extract_frequency(config)
    step = pd.Timedelta(freq)
    if step <= pd.Timedelta(0):
        raise ValueError(f"Sequence frequency must be positive, got {freq!r}.")

    ts_dtype = df["timestamp"].dtype

    aligned_mask = _align_mask_to_df(df, mask) if mask is not None else None

    if df.empty:
        return _empty_result(lookback_i, n_features, ts_dtype)

    met_feature_indices = [
        idx for idx, col in enumerate(feature_cols) if col in METEOROLOGICAL_FEATURES
    ]

    x_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    meta_chunks: list[pd.DataFrame] = []

    work_cols = ["timestamp", "sensor_id", "aqms_id", "pm25", "pm25_observed"] + [
        c for c in feature_cols if c not in ("pm25",)
    ]
    unique_work_cols = list(dict.fromkeys(work_cols))

    for sensor_id in sorted(df["sensor_id"].astype("string").unique().tolist()):
        sensor_sel = df["sensor_id"].astype("string") == sensor_id
        sensor_df = df.loc[sensor_sel, unique_work_cols].sort_values("timestamp", kind="mergesort")
        n_sensor = len(sensor_df)
        if n_sensor < lookback_i + 1:
            continue

        ts_series = sensor_df["timestamp"]
        t0 = ts_series.iloc[0]
        t_max = ts_series.iloc[-1]
        deltas = ts_series - t0
        if (deltas % step != pd.Timedelta(0)).any():
            raise ValueError(
                f"Timestamps for sensor '{sensor_id}' are not aligned to {freq} intervals."
            )

        grid_len = int((t_max - t0) // step) + 1
        min_required_len = lookback_i + horizon_i
        if grid_len < min_required_len:
            continue

        grid = _populate_sensor_grid(
            sensor_df,
            t0=t0,
            grid_len=grid_len,
            step=step,
            feature_cols=feature_cols,
            met_feature_indices=met_feature_indices,
            met_nan_policy=met_nan_policy,
            aligned_mask=aligned_mask,
        )
        gates = _compute_window_gate_masks(
            row_present=grid["row_present"],
            feat_grid=grid["feat_grid"],
            pm25_grid=grid["pm25_grid"],
            obs_grid=grid["obs_grid"],
            masked_grid=grid["masked_grid"],
            lookback=lookback_i,
            horizon=horizon_i,
        )
        valid_idx = np.flatnonzero(gates["valid"])
        if len(valid_idx) == 0:
            continue

        x_chunks.append(np.ascontiguousarray(gates["win_feats"][valid_idx], dtype=np.float32))
        y_chunks.append(np.ascontiguousarray(gates["tgt_pm25"][valid_idx], dtype=np.float32))

        grid_ts = pd.date_range(start=t0, periods=grid_len, freq=step)
        win_start_idx = valid_idx
        win_end_idx = valid_idx + lookback_i - 1
        tgt_idx = valid_idx + lookback_i + horizon_i - 1

        meta_chunks.append(
            pd.DataFrame(
                {
                    "sensor_id": pd.Series([sensor_id] * len(valid_idx), dtype="string"),
                    "aqms_id": pd.Series(grid["aqms_grid"][tgt_idx].tolist(), dtype="string"),
                    "window_start_timestamp": grid_ts[win_start_idx],
                    "timestamp": grid_ts[win_end_idx],
                    "target_timestamp": grid_ts[tgt_idx],
                    "pm25_observed": pd.Series(gates["tgt_obs"][valid_idx], dtype=bool),
                }
            )
        )

    if not x_chunks:
        return _empty_result(lookback_i, n_features, ts_dtype)

    X = np.concatenate(x_chunks, axis=0)
    y = np.concatenate(y_chunks, axis=0)
    metadata = pd.concat(meta_chunks, ignore_index=True)
    metadata["sensor_id"] = metadata["sensor_id"].astype("string")
    metadata["aqms_id"] = metadata["aqms_id"].astype("string")
    metadata["pm25_observed"] = metadata["pm25_observed"].astype(bool)
    return X, y, metadata
