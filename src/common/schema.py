"""Canonical long-format dataset schema definition, loading, and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Literal

import numpy as np
import pandas as pd


DatasetStage = Literal["raw", "masked", "imputed"]
VALID_STAGES: tuple[str, ...] = ("raw", "masked", "imputed")


CANONICAL_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "sensor_id",
    "aqms_id",
    "pm25",
    "temperature_c",
    "relative_humidity_pct",
    "wind_speed_mps",
    "wind_direction_deg",
    "latitude",
    "longitude",
    "altitude_m",
    "pm25_observed",
)

ID_COLUMNS: tuple[str, ...] = ("sensor_id", "aqms_id")

FLOAT_COLUMNS: tuple[str, ...] = (
    "pm25",
    "temperature_c",
    "relative_humidity_pct",
    "wind_speed_mps",
    "wind_direction_deg",
    "latitude",
    "longitude",
    "altitude_m",
)

BOOLEAN_COLUMNS: tuple[str, ...] = ("pm25_observed",)


class SchemaValidationError(ValueError):
    """Raised when a DataFrame violates the canonical dataset schema or invariants."""


def _is_strict_string_series(series: pd.Series) -> bool:
    """Return True if the series holds string identifiers (not numeric/mixed)."""
    if isinstance(series.dtype, pd.StringDtype):
        return True
    if series.dtype == object:
        non_null = series.dropna()
        return bool(all(isinstance(value, str) for value in non_null))
    return False


def _validate_bounds(
    series: pd.Series,
    column: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> None:
    """Check finite values and optional physical bounds on non-null float entries."""
    non_null = series.dropna()
    if non_null.empty:
        return

    values = non_null.to_numpy(dtype=np.float64, copy=False)
    if not np.isfinite(values).all():
        raise SchemaValidationError(
            f"Column '{column}' contains non-finite values (inf or -inf)."
        )
    if min_value is not None and (values < min_value).any():
        bad_min = float(values.min())
        raise SchemaValidationError(
            f"Column '{column}' has values below minimum {min_value} (min={bad_min})."
        )
    if max_value is not None and (values > max_value).any():
        bad_max = float(values.max())
        raise SchemaValidationError(
            f"Column '{column}' has values above maximum {max_value} (max={bad_max})."
        )


def validate_processed_data(
    df: pd.DataFrame,
    *,
    stage: DatasetStage = "raw",
    allow_extra_columns: bool = False,
    require_tz_aware: bool = True,
    allow_empty: bool = False,
) -> None:
    """Validate a DataFrame against the canonical long-format dataset schema.

    Parameters
    ----------
    df:
        DataFrame to validate. Validation inspects without mutating or dropping rows.
    stage:
        Pipeline stage controlling ``pm25`` vs ``pm25_observed`` rules:
        - ``"raw"``: original Member 1 data; ``pm25_observed == True`` requires
          non-NaN ``pm25`` and ``pm25_observed == False`` requires NaN ``pm25``.
        - ``"masked"``: after artificial masking; originally observed rows
          (``pm25_observed == True``) may have NaN ``pm25``, while originally
          missing rows (``pm25_observed == False``) must still have NaN ``pm25``.
        - ``"imputed"``: after imputation; both originally observed and
          originally missing rows may contain valid numeric estimates or NaN
          (for un-imputable/no-imputation cases), while ``pm25_observed``
          remains an unchanged indicator of original observation status.
    """
    if stage not in VALID_STAGES:
        raise SchemaValidationError(
            f"Invalid validation stage {stage!r}; expected one of {VALID_STAGES}."
        )

    if not isinstance(df, pd.DataFrame):
        raise SchemaValidationError(
            f"Expected a pandas DataFrame, got {type(df).__name__}."
        )

    missing_columns = [col for col in CANONICAL_COLUMNS if col not in df.columns]
    if missing_columns:
        raise SchemaValidationError(
            f"Missing required canonical columns: {missing_columns}"
        )

    if not allow_extra_columns:
        extra_columns = [col for col in df.columns if col not in CANONICAL_COLUMNS]
        if extra_columns:
            raise SchemaValidationError(
                f"Unexpected non-canonical columns present: {extra_columns}"
            )

    if not allow_empty and df.empty:
        raise SchemaValidationError(
            "Dataset is empty; canonical processed dataset must contain at least one row."
        )

    # 1. Timestamp validation
    ts = df["timestamp"]
    if not pd.api.types.is_datetime64_any_dtype(ts):
        raise SchemaValidationError(
            f"Column 'timestamp' must have a datetime64 dtype, got '{ts.dtype}'."
        )
    if require_tz_aware and not isinstance(ts.dtype, pd.DatetimeTZDtype):
        raise SchemaValidationError(
            "Column 'timestamp' must be timezone-aware (e.g. datetime64[ns, UTC])."
        )
    if ts.isna().any():
        raise SchemaValidationError("Column 'timestamp' must not contain null/NaT values.")

    # 2. Identifier column validation (must remain strings, never coerced ints)
    for col in ID_COLUMNS:
        series = df[col]
        if not _is_strict_string_series(series):
            raise SchemaValidationError(
                f"Identifier column '{col}' must have string dtype to preserve formatting, "
                f"got '{series.dtype}'."
            )
        if series.isna().any():
            raise SchemaValidationError(
                f"Identifier column '{col}' must not contain null values."
            )
        if (series.astype("string").str.strip() == "").any():
            raise SchemaValidationError(
                f"Identifier column '{col}' must not contain empty or blank strings."
            )

    # 3. Float numeric columns validation (missing values must remain NaN, float dtype)
    for col in FLOAT_COLUMNS:
        series = df[col]
        if not pd.api.types.is_float_dtype(series):
            raise SchemaValidationError(
                f"Numeric column '{col}' must have floating-point dtype, got '{series.dtype}'."
            )

    _validate_bounds(df["pm25"], "pm25", min_value=0.0)
    _validate_bounds(df["temperature_c"], "temperature_c")
    _validate_bounds(df["relative_humidity_pct"], "relative_humidity_pct", min_value=0.0)
    _validate_bounds(df["wind_speed_mps"], "wind_speed_mps", min_value=0.0)
    _validate_bounds(df["wind_direction_deg"], "wind_direction_deg", min_value=0.0, max_value=360.0)
    _validate_bounds(df["latitude"], "latitude", min_value=-90.0, max_value=90.0)
    _validate_bounds(df["longitude"], "longitude", min_value=-180.0, max_value=180.0)
    _validate_bounds(df["altitude_m"], "altitude_m")

    # 4. Observation indicator validation
    obs = df["pm25_observed"]
    if not pd.api.types.is_bool_dtype(obs):
        raise SchemaValidationError(
            f"Column 'pm25_observed' must have boolean dtype, got '{obs.dtype}'."
        )
    if obs.isna().any():
        raise SchemaValidationError(
            "Column 'pm25_observed' must not contain null values."
        )

    # 5. Stage-aware consistency between pm25 and pm25_observed.
    # pm25_observed always records original source-data availability and is never
    # overwritten by Member 2 masking or imputation.
    obs_mask = obs.to_numpy(dtype=bool, copy=False)
    pm25_na_mask = df["pm25"].isna().to_numpy(dtype=bool, copy=False)

    if stage == "raw":
        observed_but_nan = obs_mask & pm25_na_mask
        if observed_but_nan.any():
            count = int(observed_but_nan.sum())
            raise SchemaValidationError(
                f"Found {count} rows where 'pm25_observed' is True but 'pm25' is NaN "
                "(not allowed in 'raw' stage)."
            )

    if stage in ("raw", "masked"):
        missing_but_filled = (~obs_mask) & (~pm25_na_mask)
        if missing_but_filled.any():
            count = int(missing_but_filled.sum())
            raise SchemaValidationError(
                f"Found {count} rows where 'pm25_observed' is False but 'pm25' is non-NaN "
                f"(originally missing PM2.5 must remain NaN in '{stage}' stage)."
            )

    # 6. Uniqueness of (sensor_id, timestamp)
    duplicates = df.duplicated(subset=["sensor_id", "timestamp"], keep=False)
    if duplicates.any():
        count = int(duplicates.sum())
        raise SchemaValidationError(
            f"Found {count} rows with duplicate (sensor_id, timestamp) pairs."
        )


def _parse_boolean_column(series: pd.Series, column: str) -> pd.Series:
    """Strictly parse a CSV string/bool series into numpy bool without silent coercion."""
    if pd.api.types.is_bool_dtype(series) and not series.isna().any():
        return series.astype(bool)

    if series.isna().any():
        raise SchemaValidationError(
            f"Column '{column}' contains missing values; boolean indicator cannot be null."
        )

    mapping = {"true": True, "false": False}
    parsed: list[bool] = []
    for raw in series.astype(str):
        key = raw.strip().lower()
        if key not in mapping:
            raise SchemaValidationError(
                f"Invalid boolean value {raw!r} in column '{column}'."
            )
        parsed.append(mapping[key])
    return pd.Series(parsed, index=series.index, dtype=bool, name=column)


def cast_to_canonical_dtypes(
    df: pd.DataFrame,
    *,
    timezone: str = "UTC",
    columns: Iterable[str] = CANONICAL_COLUMNS,
) -> pd.DataFrame:
    """Return a copy of df formatted with canonical column order and pandas dtypes."""
    result = df.copy()
    ordered = list(columns)
    missing = [col for col in ordered if col not in result.columns]
    if missing:
        raise SchemaValidationError(f"Missing required canonical columns: {missing}")

    try:
        parsed_ts = pd.to_datetime(result["timestamp"], utc=True, format="ISO8601")
    except (ValueError, TypeError):
        try:
            parsed_ts = pd.to_datetime(result["timestamp"], utc=True)
        except Exception as exc:
            raise SchemaValidationError(
                "Column 'timestamp' contains unparseable datetime values."
            ) from exc

    if timezone.upper() != "UTC":
        parsed_ts = parsed_ts.dt.tz_convert(timezone)
    result["timestamp"] = parsed_ts

    for col in ID_COLUMNS:
        if result[col].isna().any():
            raise SchemaValidationError(
                f"Identifier column '{col}' must not contain null values."
            )
        result[col] = result[col].astype("string")

    for col in FLOAT_COLUMNS:
        try:
            result[col] = pd.to_numeric(result[col], errors="raise").astype("float64")
        except Exception as exc:
            raise SchemaValidationError(
                f"Numeric column '{col}' contains non-numeric values."
            ) from exc

    result["pm25_observed"] = _parse_boolean_column(
        result["pm25_observed"], "pm25_observed"
    )

    extra = [col for col in result.columns if col not in ordered]
    return result[ordered + extra]


def load_processed_data(
    path: str,
    *,
    timezone: str = "UTC",
    validate: bool = True,
    stage: DatasetStage = "raw",
    allow_extra_columns: bool = False,
) -> pd.DataFrame:
    """Load a canonical processed dataset from CSV while preserving schema and IDs.

    Parameters
    ----------
    path:
        Path to the processed or synthetic canonical CSV dataset.
    timezone:
        Target timezone for the parsed timestamp column (default: 'UTC').
    validate:
        Whether to run canonical schema validation after loading.
    stage:
        Pipeline stage ('raw', 'masked', or 'imputed') passed to
        ``validate_processed_data`` when ``validate=True``.
    allow_extra_columns:
        Whether to permit non-canonical columns during validation.
    """
    if stage not in VALID_STAGES:
        raise SchemaValidationError(
            f"Invalid validation stage {stage!r}; expected one of {VALID_STAGES}."
        )

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Processed dataset file not found: {file_path}")

    if file_path.suffix.lower() != ".csv":
        raise ValueError(
            f"Unsupported dataset file format '{file_path.suffix}'. "
            "Canonical loader currently expects '.csv' files."
        )

    header_df = pd.read_csv(file_path, nrows=0)
    missing_cols = [col for col in CANONICAL_COLUMNS if col not in header_df.columns]
    if missing_cols:
        raise SchemaValidationError(
            f"Missing required canonical columns in '{file_path}': {missing_cols}"
        )

    read_dtypes: dict[str, str] = {
        "timestamp": "string",
        "sensor_id": "string",
        "aqms_id": "string",
        "pm25_observed": "string",
    }
    raw_df = pd.read_csv(
        file_path,
        dtype=read_dtypes,
        keep_default_na=True,
    )

    typed_df = cast_to_canonical_dtypes(raw_df, timezone=timezone)
    if validate:
        validate_processed_data(
            typed_df,
            stage=stage,
            allow_extra_columns=allow_extra_columns,
        )
    return typed_df
