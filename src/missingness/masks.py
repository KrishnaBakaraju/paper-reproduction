"""Reproducible artificial missingness-mask generation and application (Member 2).

All availability levels (0.9, 0.6, 0.3) represent DATA AVAILABILITY fractions,
never missingness percentages. Masks only hide originally observed PM2.5 values
and never modify ``pm25_observed``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.common.schema import validate_processed_data


MASK_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "sensor_id",
    "artificially_masked",
    "availability_target",
    "seed",
)


class MaskValidationError(ValueError):
    """Raised when a missingness mask or masking configuration is invalid."""


def _get_masking_cfg(config: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(config, dict):
        return {}
    if "missingness" in config and isinstance(config["missingness"], dict):
        return dict(config["missingness"].get("masking", {}))
    if "masking" in config and isinstance(config["masking"], dict):
        return dict(config["masking"])
    return dict(config)


def _compute_n_to_mask(
    n_total: int,
    n_observed: int,
    availability: float,
    mode: str,
) -> int:
    """Compute how many originally observed rows to artificially mask."""
    if n_observed == 0:
        return 0
    if mode == "observed_subset":
        keep_count = int(round(availability * n_observed))
        return max(0, min(n_observed, n_observed - keep_count))
    if mode == "overall_dataset":
        target_available = int(round(availability * n_total))
        if target_available >= n_observed:
            return 0
        return max(0, min(n_observed, n_observed - target_available))
    raise MaskValidationError(
        f"Unsupported availability_target_mode={mode!r}; "
        "expected 'observed_subset' or 'overall_dataset'."
    )


def _select_indices_random(
    observed_positions: np.ndarray,
    n_to_mask: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if n_to_mask <= 0 or len(observed_positions) == 0:
        return np.empty(0, dtype=np.int64)
    chosen = rng.choice(observed_positions, size=min(n_to_mask, len(observed_positions)), replace=False)
    return np.asarray(chosen, dtype=np.int64)


def _select_indices_blocks(
    observed_positions: np.ndarray,
    n_to_mask: int,
    rng: np.random.Generator,
    min_len: int,
    max_len: int,
) -> np.ndarray:
    """Select contiguous blocks along observed_positions until n_to_mask is reached."""
    n_obs = len(observed_positions)
    if n_to_mask <= 0 or n_obs == 0:
        return np.empty(0, dtype=np.int64)
    if n_to_mask >= n_obs:
        return observed_positions.copy()

    selected = np.zeros(n_obs, dtype=bool)
    remaining = n_to_mask
    attempts = 0
    max_attempts = max(200, n_obs * 2)

    while remaining > 0 and attempts < max_attempts:
        attempts += 1
        block_len = int(rng.integers(min_len, max_len + 1))
        block_len = min(block_len, remaining)
        start_pos = int(rng.integers(0, n_obs))
        end_pos = min(n_obs, start_pos + block_len)
        newly_marked = int((~selected[start_pos:end_pos]).sum())
        if newly_marked > 0:
            selected[start_pos:end_pos] = True
            remaining = n_to_mask - int(selected.sum())

    if remaining > 0:
        unselected = np.flatnonzero(~selected)
        extra = rng.choice(unselected, size=min(remaining, len(unselected)), replace=False)
        selected[extra] = True

    return observed_positions[selected]


def generate_missing_mask(
    df: pd.DataFrame,
    availability: float,
    seed: int,
    config: dict,
) -> pd.DataFrame:
    """Generate a reproducible artificial missingness mask for originally observed PM2.5.

    Parameters
    ----------
    df:
        Canonical raw dataset (`stage="raw"`). Never mutated.
    availability:
        Target DATA AVAILABILITY fraction in `(0, 1]` (e.g., `0.9`, `0.6`, `0.3`).
    seed:
        Deterministic random seed.
    config:
        Configuration dictionary (reads `missingness.masking` settings).
    """
    if not isinstance(availability, (int, float)) or not (0.0 < float(availability) <= 1.0):
        raise MaskValidationError(
            f"availability must be in (0.0, 1.0], got {availability!r}."
        )
    availability_f = float(availability)

    validate_processed_data(df, stage="raw", allow_extra_columns=True)

    mask_cfg = _get_masking_cfg(config)
    target_mode = str(mask_cfg.get("availability_target_mode", "observed_subset"))
    pattern = str(mask_cfg.get("pattern", "random"))
    stratify_by_sensor = bool(mask_cfg.get("stratify_by_sensor", True))
    block_min = int(mask_cfg.get("block_min_hours", 4))
    block_max = int(mask_cfg.get("block_max_hours", 24))

    if pattern not in ("random", "block"):
        raise MaskValidationError(
            f"Unsupported masking pattern={pattern!r}; expected 'random' or 'block'."
        )

    rng = np.random.default_rng(int(seed))
    masked_flags = np.zeros(len(df), dtype=bool)
    obs_array = df["pm25_observed"].to_numpy(dtype=bool, copy=False)

    if stratify_by_sensor:
        sensor_series = df["sensor_id"].astype("string")
        for sensor_id in sorted(sensor_series.unique().tolist()):
            sensor_pos = np.flatnonzero((sensor_series == sensor_id).to_numpy())
            obs_pos = sensor_pos[obs_array[sensor_pos]]
            n_to_mask = _compute_n_to_mask(
                len(sensor_pos), len(obs_pos), availability_f, target_mode
            )
            if pattern == "random":
                chosen = _select_indices_random(obs_pos, n_to_mask, rng)
            else:
                chosen = _select_indices_blocks(obs_pos, n_to_mask, rng, block_min, block_max)
            masked_flags[chosen] = True
    else:
        obs_pos = np.flatnonzero(obs_array)
        n_to_mask = _compute_n_to_mask(
            len(df), len(obs_pos), availability_f, target_mode
        )
        if pattern == "random":
            chosen = _select_indices_random(obs_pos, n_to_mask, rng)
        else:
            chosen = _select_indices_blocks(obs_pos, n_to_mask, rng, block_min, block_max)
        masked_flags[chosen] = True

    mask_df = pd.DataFrame(
        {
            "timestamp": df["timestamp"].copy(),
            "sensor_id": df["sensor_id"].astype("string").copy(),
            "artificially_masked": pd.Series(masked_flags, index=df.index, dtype=bool),
            "availability_target": pd.Series(
                np.full(len(df), availability_f, dtype=np.float64),
                index=df.index,
                dtype="float64",
            ),
            "seed": pd.Series(
                np.full(len(df), int(seed), dtype=np.int64),
                index=df.index,
                dtype="int64",
            ),
        },
        index=df.index,
    )
    return mask_df


def validate_mask_alignment(df: pd.DataFrame, mask: pd.DataFrame) -> None:
    """Verify mask columns, index alignment, sensor/timestamp match, and observed-only masking."""
    if not isinstance(mask, pd.DataFrame):
        raise MaskValidationError(f"mask must be a DataFrame, got {type(mask).__name__}.")

    required = ("timestamp", "sensor_id", "artificially_masked")
    missing = [c for c in required if c not in mask.columns]
    if missing:
        raise MaskValidationError(f"Mask missing required columns: {missing}")

    if not df.index.equals(mask.index):
        raise MaskValidationError("Mask index does not match dataset index.")

    if not pd.api.types.is_bool_dtype(mask["artificially_masked"]) or mask["artificially_masked"].isna().any():
        raise MaskValidationError("Mask column 'artificially_masked' must be non-null boolean.")

    if not df["sensor_id"].astype("string").equals(mask["sensor_id"].astype("string")):
        raise MaskValidationError("Mask 'sensor_id' values do not align with dataset.")

    if not df["timestamp"].equals(mask["timestamp"]):
        raise MaskValidationError("Mask 'timestamp' values do not align with dataset.")

    invalid_targets = (~df["pm25_observed"].to_numpy(dtype=bool)) & mask["artificially_masked"].to_numpy(dtype=bool)
    if invalid_targets.any():
        count = int(invalid_targets.sum())
        raise MaskValidationError(
            f"Mask attempts to artificially hide {count} originally missing PM2.5 rows."
        )


def apply_missing_mask(
    df: pd.DataFrame,
    mask: pd.DataFrame,
) -> pd.DataFrame:
    """Apply an artificial missingness mask to a raw canonical DataFrame.

    Returns a new copy with artificially masked ``pm25`` entries set to ``NaN``
    while keeping ``pm25_observed`` strictly unchanged.
    """
    validate_processed_data(df, stage="raw", allow_extra_columns=True)
    validate_mask_alignment(df, mask)

    masked_df = df.copy(deep=True)
    to_hide = mask["artificially_masked"].to_numpy(dtype=bool, copy=False)
    masked_df.loc[to_hide, "pm25"] = np.nan

    validate_processed_data(masked_df, stage="masked", allow_extra_columns=True)
    return masked_df


def summarize_mask(df: pd.DataFrame, mask: pd.DataFrame) -> dict[str, Any]:
    """Compute requested vs achieved availability and per-sensor masking diagnostics."""
    validate_mask_alignment(df, mask)
    total_rows = int(len(df))
    orig_obs = df["pm25_observed"].to_numpy(dtype=bool)
    art_masked = mask["artificially_masked"].to_numpy(dtype=bool)
    remaining_obs = orig_obs & (~art_masked)

    per_sensor: dict[str, dict[str, Any]] = {}
    for sid, group_idx in df.groupby("sensor_id", sort=True).groups.items():
        pos = df.index.get_indexer(group_idx)
        n_s = int(len(pos))
        s_orig_obs = int(orig_obs[pos].sum())
        s_art_masked = int(art_masked[pos].sum())
        s_rem_obs = int(remaining_obs[pos].sum())
        per_sensor[str(sid)] = {
            "total_rows": n_s,
            "originally_observed": s_orig_obs,
            "originally_missing": n_s - s_orig_obs,
            "artificially_masked": s_art_masked,
            "remaining_available": s_rem_obs,
            "achieved_overall_availability": round(s_rem_obs / n_s, 6) if n_s else 0.0,
            "achieved_observed_availability": round(s_rem_obs / s_orig_obs, 6) if s_orig_obs else 0.0,
            "original_availability": round(s_orig_obs / n_s, 6) if n_s else 0.0,
        }

    req_avail = (
        float(mask["availability_target"].iloc[0])
        if "availability_target" in mask.columns and not mask.empty
        else None
    )
    n_orig_obs = int(orig_obs.sum())
    n_art_masked = int(art_masked.sum())
    n_rem_obs = int(remaining_obs.sum())

    return {
        "requested_availability": req_avail,
        "original_availability": round(n_orig_obs / total_rows, 6) if total_rows else 0.0,
        "total_rows": total_rows,
        "originally_observed_count": n_orig_obs,
        "originally_missing_count": total_rows - n_orig_obs,
        "artificially_masked_count": n_art_masked,
        "remaining_available_count": n_rem_obs,
        "achieved_overall_availability": round(n_rem_obs / total_rows, 6) if total_rows else 0.0,
        "achieved_observed_availability": round(n_rem_obs / n_orig_obs, 6) if n_orig_obs else 0.0,
        "per_sensor": per_sensor,
    }
