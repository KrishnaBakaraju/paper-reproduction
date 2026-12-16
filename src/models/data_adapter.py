"""Wide-to-canonical PM2.5 dataset adapter for Member 4.

Converts Member 1's 26-column wide master DataFrame (retaining raw PurpleAir
``pm25_atm_a`` / ``pm25_atm_b`` channels and observation flags) into the
12-column canonical schema defined in ``src/common/schema.py`` without any
imputation, interpolation, cross-row computation, or A/B saturation filtering.

Provisional default rule (``atm_ab_mean_both``):
- Requires both ``pm25_atm_a_observed`` and ``pm25_atm_b_observed`` to be True,
  agreeing 1:1 with non-null status of ``pm25_atm_a`` and ``pm25_atm_b``.
- Requires both channel values to be finite and non-negative (>= 0.0).
- Computes ``pm25 = (pm25_atm_a + pm25_atm_b) / 2.0`` and sets
  ``pm25_observed = True``; otherwise sets ``pm25 = NaN`` and
  ``pm25_observed = False``.

Unresolved research decisions intentionally NOT implemented here:
- Single-channel fallback when only one of channel A or B is observed.
- A/B disagreement QC filtering or channel saturation threshold removal.
- Final team sign-off between ``pm2.5_atm`` vs ``pm2.5_cf_1``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import get_project_root, load_yaml
from src.common.schema import (
    CANONICAL_COLUMNS,
    SchemaValidationError,
    cast_to_canonical_dtypes,
    load_processed_data,
    validate_processed_data,
)


DEFAULT_CHANNEL_RULE = "atm_ab_mean_both"
APPROVED_CHANNEL_RULES: tuple[str, ...] = (DEFAULT_CHANNEL_RULE,)

REQUIRED_WIDE_INPUT_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "sensor_id",
    "aqms_id",
    "pm25_atm_a",
    "pm25_atm_b",
    "pm25_atm_a_observed",
    "pm25_atm_b_observed",
    "temperature_c",
    "relative_humidity_pct",
    "wind_speed_mps",
    "wind_direction_deg",
    "latitude",
    "longitude",
    "altitude_m",
)

UNRESOLVED_CHANNEL_DECISIONS: tuple[str, ...] = (
    "single_channel_fallback: unimplemented (strict dual-channel observation required).",
    "saturation_and_ab_qc_filtering: unimplemented (ab_qc_applied=False; raw ATM mean preserved).",
    "pm25_variant_selection: provisional ATM average (pm2.5_atm vs pm2.5_cf_1 pending sign-off).",
)


def resolve_adapter_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve and validate Member 4 wide-to-canonical adapter configuration."""
    resolved: dict[str, Any] = {
        "channel_rule": DEFAULT_CHANNEL_RULE,
        "dual_channel_required": True,
        "ab_qc_applied": False,
    }
    models_yaml = get_project_root() / "configs" / "models.yaml"
    if models_yaml.exists():
        loaded = load_yaml(models_yaml)
        yaml_adapter = loaded.get("models", {}).get("data_adapter")
        if isinstance(yaml_adapter, dict):
            resolved.update(yaml_adapter)

    if isinstance(config, dict):
        override: Any = None
        if isinstance(config.get("models"), dict) and isinstance(
            config["models"].get("data_adapter"), dict
        ):
            override = config["models"]["data_adapter"]
        elif isinstance(config.get("data_adapter"), dict):
            override = config["data_adapter"]
        elif any(k in resolved for k in config):
            override = config
        if isinstance(override, dict):
            resolved.update(override)

    channel_rule = str(resolved.get("channel_rule", DEFAULT_CHANNEL_RULE)).strip().lower()
    if channel_rule not in APPROVED_CHANNEL_RULES:
        raise ValueError(
            f"Unsupported channel_rule={channel_rule!r}; only {APPROVED_CHANNEL_RULES} is approved. "
            "Single-channel fallback, CF_1 selection, and A/B saturation filtering remain "
            "unresolved research decisions."
        )
    if not bool(resolved.get("dual_channel_required", True)):
        raise ValueError(
            "dual_channel_required=False is not supported; single-channel fallback "
            "remains an unresolved research decision."
        )
    if bool(resolved.get("ab_qc_applied", False)):
        raise ValueError(
            "ab_qc_applied=True is not supported; saturation/QC threshold filtering "
            "remains an unresolved research decision."
        )

    return {
        "channel_rule": channel_rule,
        "dual_channel_required": True,
        "ab_qc_applied": False,
    }


def _parse_strict_bool_series(series: pd.Series, column: str) -> pd.Series:
    """Parse boolean or strict 'true'/'false' string values without silent coercion."""
    if pd.api.types.is_bool_dtype(series):
        if series.isna().any():
            raise SchemaValidationError(
                f"Column '{column}' contains missing values; boolean indicator cannot be null."
            )
        return series.astype(bool)

    if series.isna().any():
        raise SchemaValidationError(
            f"Column '{column}' contains missing values; boolean indicator cannot be null."
        )

    mapping = {"true": True, "false": False}
    parsed: list[bool] = []
    for raw in series:
        if isinstance(raw, (bool, np.bool_)):
            parsed.append(bool(raw))
        elif isinstance(raw, str):
            key = raw.strip().lower()
            if key not in mapping:
                raise SchemaValidationError(
                    f"Invalid boolean value {raw!r} in column '{column}'."
                )
            parsed.append(mapping[key])
        else:
            raise SchemaValidationError(
                f"Invalid boolean value {raw!r} ({type(raw).__name__}) in column '{column}'."
            )
    return pd.Series(parsed, index=series.index, dtype=bool, name=column)


def _validate_wide_id_series(series: pd.Series, column: str) -> None:
    """Validate identifier columns are non-null strings without silent int coercion."""
    if series.isna().any():
        raise SchemaValidationError(f"Identifier column '{column}' must not contain null values.")
    if isinstance(series.dtype, pd.StringDtype):
        is_str = True
    elif series.dtype == object:
        is_str = bool(all(isinstance(v, str) for v in series))
    else:
        is_str = False
    if not is_str:
        raise SchemaValidationError(
            f"Identifier column '{column}' must have string dtype to preserve formatting, "
            f"got '{series.dtype}'."
        )
    if (series.astype("string").str.strip() == "").any():
        raise SchemaValidationError(
            f"Identifier column '{column}' must not contain empty or blank strings."
        )


def _parse_and_validate_channel(
    df: pd.DataFrame,
    *,
    value_col: str,
    obs_col: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Parse one raw PM2.5 channel and validate exact agreement with its observed flag."""
    try:
        numeric_series = pd.to_numeric(df[value_col], errors="raise").astype("float64")
    except Exception as exc:
        raise SchemaValidationError(
            f"Channel column '{value_col}' contains non-numeric values: {exc}"
        ) from exc

    obs_series = _parse_strict_bool_series(df[obs_col], obs_col)
    obs_arr = obs_series.to_numpy(dtype=bool, copy=False)
    val_arr = numeric_series.to_numpy(dtype=np.float64, copy=False)
    non_null_arr = ~np.isnan(val_arr)

    if np.any(obs_arr != non_null_arr):
        mismatch_count = int(np.sum(obs_arr != non_null_arr))
        raise SchemaValidationError(
            f"Observation flag '{obs_col}' disagrees with '{value_col}' non-null status "
            f"on {mismatch_count} row(s). Refusing to silently repair inconsistent raw flags."
        )
    return val_arr, obs_arr


def adapt_wide_pm25_to_canonical(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    timezone: str = "UTC",
) -> pd.DataFrame:
    """Adapt Member 1 wide multi-channel PM2.5 DataFrame to the 12-column canonical schema.

    Applies the provisional ``atm_ab_mean_both`` rule independently per row:
    averages ``pm25_atm_a`` and ``pm25_atm_b`` when both ``*_observed`` flags are
    True and both values are finite and ``>= 0.0``; otherwise sets ``pm25 = NaN``
    and ``pm25_observed = False``. Does not mutate ``df`` and rejects already
    canonical DataFrames to prevent double-adaptation.
    """
    if not isinstance(df, pd.DataFrame):
        raise SchemaValidationError(
            f"Expected a pandas DataFrame, got {type(df).__name__}."
        )

    adapter_cfg = resolve_adapter_config(config)
    _ = adapter_cfg["channel_rule"]

    already_canonical = [col for col in ("pm25", "pm25_observed") if col in df.columns]
    if already_canonical:
        raise SchemaValidationError(
            f"Input DataFrame already contains canonical column(s) {already_canonical}; "
            "refusing to apply wide-to-canonical adapter twice."
        )

    missing_cols = [col for col in REQUIRED_WIDE_INPUT_COLUMNS if col not in df.columns]
    if missing_cols:
        raise SchemaValidationError(
            f"Wide DataFrame missing required columns: {missing_cols}"
        )

    if df.empty:
        raise SchemaValidationError(
            "Dataset is empty; wide dataset must contain at least one row."
        )

    _validate_wide_id_series(df["sensor_id"], "sensor_id")
    _validate_wide_id_series(df["aqms_id"], "aqms_id")

    atm_a, obs_a = _parse_and_validate_channel(
        df, value_col="pm25_atm_a", obs_col="pm25_atm_a_observed"
    )
    atm_b, obs_b = _parse_and_validate_channel(
        df, value_col="pm25_atm_b", obs_col="pm25_atm_b_observed"
    )

    both_valid = (
        obs_a
        & obs_b
        & np.isfinite(atm_a)
        & np.isfinite(atm_b)
        & (atm_a >= 0.0)
        & (atm_b >= 0.0)
    )
    pm25 = np.full(len(df), np.nan, dtype=np.float64)
    pm25[both_valid] = 0.5 * (atm_a[both_valid] + atm_b[both_valid])
    pm25_observed = both_valid.astype(bool)

    canonical_input = pd.DataFrame(
        {
            "timestamp": df["timestamp"].copy(),
            "sensor_id": df["sensor_id"].astype("string"),
            "aqms_id": df["aqms_id"].astype("string"),
            "pm25": pm25,
            "temperature_c": df["temperature_c"].copy(),
            "relative_humidity_pct": df["relative_humidity_pct"].copy(),
            "wind_speed_mps": df["wind_speed_mps"].copy(),
            "wind_direction_deg": df["wind_direction_deg"].copy(),
            "latitude": df["latitude"].copy(),
            "longitude": df["longitude"].copy(),
            "altitude_m": df["altitude_m"].copy(),
            "pm25_observed": pm25_observed,
        },
        index=df.index,
    )

    canonical_df = cast_to_canonical_dtypes(
        canonical_input,
        timezone=timezone,
        columns=CANONICAL_COLUMNS,
    )
    canonical_df = (
        canonical_df[list(CANONICAL_COLUMNS)]
        .sort_values(["sensor_id", "timestamp"], kind="mergesort")
        .reset_index(drop=True)
    )
    validate_processed_data(
        canonical_df,
        stage="raw",
        allow_extra_columns=False,
        require_tz_aware=True,
        allow_empty=False,
    )
    return canonical_df


def load_canonical_or_wide_dataset(
    path: str | Path,
    *,
    config: dict[str, Any] | None = None,
    timezone: str = "UTC",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load either a 12-column canonical CSV or a wide PM2.5 CSV into canonical form.

    Canonical CSVs are loaded directly through Member 1's ``load_processed_data``
    without invoking the adapter. Wide CSVs are adapted once via
    ``adapt_wide_pm25_to_canonical`` and returned alongside provenance metadata.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Processed dataset file not found: {file_path}")
    if file_path.suffix.lower() != ".csv":
        raise ValueError(
            f"Unsupported dataset file format '{file_path.suffix}'. "
            "Dataset loader currently expects '.csv' files."
        )

    header_cols = list(pd.read_csv(file_path, nrows=0).columns)
    has_canonical = all(col in header_cols for col in CANONICAL_COLUMNS)
    has_wide = all(col in header_cols for col in REQUIRED_WIDE_INPUT_COLUMNS)

    if has_canonical and not has_wide:
        df = load_processed_data(
            str(file_path),
            timezone=timezone,
            validate=True,
            stage="raw",
            allow_extra_columns=False,
        )
        return df, {
            "dataset_format": "canonical_12col",
            "adapter_applied": False,
            "channel_rule": None,
            "dual_channel_required": None,
            "ab_qc_applied": False,
            "unresolved_channel_decisions": [],
        }

    if has_wide and not ("pm25" in header_cols or "pm25_observed" in header_cols):
        adapter_cfg = resolve_adapter_config(config)
        read_dtypes: dict[str, str] = {
            "timestamp": "string",
            "sensor_id": "string",
            "aqms_id": "string",
            "pm25_atm_a_observed": "string",
            "pm25_atm_b_observed": "string",
        }
        wide_raw = pd.read_csv(
            file_path,
            dtype=read_dtypes,
            keep_default_na=True,
        )
        canonical_df = adapt_wide_pm25_to_canonical(
            wide_raw,
            config=config,
            timezone=timezone,
        )
        return canonical_df, {
            "dataset_format": "wide_pm25",
            "adapter_applied": True,
            "channel_rule": adapter_cfg["channel_rule"],
            "dual_channel_required": True,
            "ab_qc_applied": False,
            "unresolved_channel_decisions": list(UNRESOLVED_CHANNEL_DECISIONS),
        }

    # Preserve canonical loader's explicit SchemaValidationError diagnostics for malformed CSVs.
    df = load_processed_data(
        str(file_path),
        timezone=timezone,
        validate=True,
        stage="raw",
        allow_extra_columns=False,
    )
    return df, {
        "dataset_format": "canonical_12col",
        "adapter_applied": False,
        "channel_rule": None,
        "dual_channel_required": None,
        "ab_qc_applied": False,
        "unresolved_channel_decisions": [],
    }
