"""Independent Random Forest and XGBoost pipeline for Member 3."""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import platform
import time
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ParameterGrid, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from src.common.config import get_project_root, load_config, load_yaml
from src.common.schema import (
    CANONICAL_COLUMNS,
    cast_to_canonical_dtypes,
    load_processed_data,
    validate_processed_data,
)
from src.missingness.imputation import (
    VALID_IMPUTATION_METHODS,
    impute_pm25_with_diagnostics,
)
from src.missingness.kriging import (
    _solve_ordinary_kriging,
    fit_empirical_variogram,
    project_coordinates,
)
from src.missingness.masks import (
    apply_missing_mask,
    generate_missing_mask,
    validate_mask_alignment,
)


DEFAULT_FEATURES: tuple[str, ...] = (
    "pm25",
    "temperature_c",
    "relative_humidity_pct",
    "wind_speed_mps",
    "wind_direction_deg",
    "latitude",
    "longitude",
    "altitude_m",
)
CLASSICAL_MODELS: tuple[str, ...] = ("rf", "xgboost")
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
METRIC_COLUMNS: tuple[str, ...] = (
    "model",
    "imputation",
    "availability",
    "run_seed",
    "split",
    "MAE",
    "RMSE",
    "R2",
    "n_samples",
)

DEFAULT_CLASSICAL_CONFIG: dict[str, Any] = {
    "seed": 42,
    "lookback_hours": 24,
    "horizon_hours": 1,
    "frequency": "1h",
    "features": list(DEFAULT_FEATURES),
    "split": {
        "train_fraction": 0.8,
        "test_fraction": 0.2,
    },
    "transform": {
        "target": "log1p",
        "duan_smearing": True,
    },
    "cross_validation": {
        "n_splits": 5,
    },
    "early_stopping": {
        "validation_fraction": 0.1,
        "rounds": 10,
    },
    "rf": {
        "params": {
            "n_estimators": 32,
            "max_depth": 10,
            "min_samples_split": 2,
            "min_samples_leaf": 4,
            "n_jobs": 1,
        },
        "grid": {
            "n_estimators": [50, 100, 200, 300, 500, 800, 1000, 2000],
            "max_depth": [5, 10, 20, 30, 40, None],
            "min_samples_split": [2, 5, 10, 20],
            "min_samples_leaf": [1, 2, 4, 8, 10],
        },
        "paper_best_params": {
            "n_estimators": 300,
            "max_depth": 40,
            "min_samples_split": 2,
            "min_samples_leaf": 4,
        },
    },
    "xgboost": {
        "params": {
            "n_estimators": 32,
            "learning_rate": 0.05,
            "max_depth": 3,
            "subsample": 0.8,
            "colsample_bytree": 1.0,
            "gamma": 0.0,
            "reg_lambda": 1.0,
            "n_jobs": 1,
            "tree_method": "hist",
        },
        "grid": {
            "n_estimators": [50, 100, 200, 300, 500, 800, 1000, 2000],
            "learning_rate": [0.001, 0.005, 0.01, 0.05, 0.1, 0.2],
            "max_depth": [3, 6, 9, 12],
            "subsample": [0.6, 0.7, 0.8, 1.0],
            "colsample_bytree": [0.6, 0.7, 0.8, 1.0],
            "gamma": [0.0, 0.1, 0.25, 0.5],
            "reg_lambda": [1.0, 10.0, 20.0, 50.0, 100.0],
        },
        "paper_best_params": {
            "n_estimators": 2000,
            "learning_rate": 0.05,
            "max_depth": 12,
            "subsample": 0.8,
            "colsample_bytree": 1.0,
            "gamma": 0.0,
            "reg_lambda": 1.0,
        },
    },
}


def _merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dicts(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_classical_config(
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load Member 3 settings without importing Member 4 modules or settings."""
    resolved = deepcopy(DEFAULT_CLASSICAL_CONFIG)
    yaml_path = get_project_root() / "configs" / "classical.yaml"
    if yaml_path.exists():
        file_config = load_yaml(yaml_path)
        section = file_config.get("classical", {})
        if not isinstance(section, dict):
            raise ValueError("configs/classical.yaml must define a 'classical' mapping.")
        resolved = _merge_dicts(resolved, section)
    if config is not None:
        override = config.get("classical", config)
        if not isinstance(override, dict):
            raise ValueError("Classical configuration override must be a mapping.")
        resolved = _merge_dicts(resolved, override)
    if resolved["lookback_hours"] != 24 or resolved["horizon_hours"] != 1:
        raise ValueError("Member 3 contract requires a 24-hour lookback and 1-hour horizon.")
    if resolved["transform"].get("target") not in ("log1p", "identity"):
        raise ValueError("classical.transform.target must be 'log1p' or 'identity'.")
    if len(resolved["features"]) == 0:
        raise ValueError("classical.features must contain at least one feature.")
    return resolved


def _apply_paper_best_parameters(
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return config using the recorded paper-best parameters for both models."""
    resolved = load_classical_config(config)
    for model_name in CLASSICAL_MODELS:
        resolved[model_name]["params"].update(
            resolved[model_name]["paper_best_params"]
        )
    return resolved


def adapt_wide_atm_to_canonical(
    wide_df: pd.DataFrame,
    *,
    timezone: str = "UTC",
) -> pd.DataFrame:
    """Convert the preserved ATM A/B channels into the shared canonical schema."""
    required = (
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
    missing = [col for col in required if col not in wide_df.columns]
    if missing:
        raise ValueError(f"Wide dataset is missing required Member 3 input columns: {missing}")
    if wide_df.empty:
        raise ValueError("Wide dataset is empty.")

    channel_a = pd.to_numeric(wide_df["pm25_atm_a"], errors="raise").to_numpy(dtype=np.float64)
    channel_b = pd.to_numeric(wide_df["pm25_atm_b"], errors="raise").to_numpy(dtype=np.float64)
    observed_a = _strict_bool_values(wide_df["pm25_atm_a_observed"], "pm25_atm_a_observed")
    observed_b = _strict_bool_values(wide_df["pm25_atm_b_observed"], "pm25_atm_b_observed")
    if np.any(observed_a != ~np.isnan(channel_a)) or np.any(observed_b != ~np.isnan(channel_b)):
        raise ValueError("ATM channel observation flags disagree with channel null values.")

    both_valid = (
        observed_a
        & observed_b
        & np.isfinite(channel_a)
        & np.isfinite(channel_b)
        & (channel_a >= 0.0)
        & (channel_b >= 0.0)
    )
    pm25 = np.full(len(wide_df), np.nan, dtype=np.float64)
    pm25[both_valid] = (channel_a[both_valid] + channel_b[both_valid]) / 2.0
    canonical = pd.DataFrame(
        {
            "timestamp": wide_df["timestamp"],
            "sensor_id": wide_df["sensor_id"],
            "aqms_id": wide_df["aqms_id"],
            "pm25": pm25,
            "temperature_c": wide_df["temperature_c"],
            "relative_humidity_pct": wide_df["relative_humidity_pct"],
            "wind_speed_mps": wide_df["wind_speed_mps"],
            "wind_direction_deg": wide_df["wind_direction_deg"],
            "latitude": wide_df["latitude"],
            "longitude": wide_df["longitude"],
            "altitude_m": wide_df["altitude_m"],
            "pm25_observed": both_valid,
        }
    )
    canonical = cast_to_canonical_dtypes(canonical, timezone=timezone)
    canonical = canonical[list(CANONICAL_COLUMNS)].sort_values(
        ["sensor_id", "timestamp"], kind="mergesort"
    ).reset_index(drop=True)
    validate_processed_data(canonical, stage="raw")
    return canonical


def _strict_bool_values(series: pd.Series, column: str) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series) and not series.isna().any():
        return series.to_numpy(dtype=bool, copy=False)
    normalized = series.astype("string").str.strip().str.lower()
    if normalized.isna().any() or not normalized.isin(("true", "false")).all():
        raise ValueError(f"Column '{column}' must contain only non-null boolean values.")
    return normalized.eq("true").to_numpy(dtype=bool)


def _resolve_leakage_safe_imputation_config(
    method: str,
    shared_config: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Keep temporal imputation settings from borrowing information across splits."""
    config = deepcopy(shared_config)
    assumptions: list[str] = []
    method_config = config["missingness"]["imputation"][method]
    if method == "mean" and method_config.get("grouping_key", "timestamp") != "timestamp":
        raise ValueError(
            "Member 3 requires timestamp-only mean imputation; hour-of-day grouping can "
            "use future-day observations."
        )
    if method == "kriging":
        method_config["temporal_handling"] = "per_timestamp"
        method_config["variogram_fitting"] = "per_timestamp_ols"
        method_config["min_observations"] = max(
            3, int(method_config.get("min_observations", 3))
        )
        assumptions.append(
            "Kriging uses per_timestamp_ols so variogram fits are local to each "
            "timestamp and are never pooled across the chronological train/test boundary; "
            "timestamps with fewer than three neighbors are left unimputed."
        )
    return config, assumptions


def load_canonical_or_wide_dataset(
    path: str | Path,
    *,
    timezone: str = "UTC",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a canonical data file or adapt Member 1's wide ATM-channel dataset."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")
    if file_path.suffix.lower() != ".csv":
        raise ValueError("Member 3 currently supports CSV datasets only.")
    columns = list(pd.read_csv(file_path, nrows=0).columns)
    if all(column in columns for column in CANONICAL_COLUMNS):
        return load_processed_data(str(file_path), timezone=timezone), {
            "dataset_format": "canonical_12col",
            "channel_rule": None,
        }
    wide_fields = (
        "pm25_atm_a",
        "pm25_atm_b",
        "pm25_atm_a_observed",
        "pm25_atm_b_observed",
    )
    if not all(column in columns for column in wide_fields):
        raise ValueError("Dataset must have the canonical schema or wide ATM A/B columns.")
    raw = pd.read_csv(
        file_path,
        dtype={
            "timestamp": "string",
            "sensor_id": "string",
            "aqms_id": "string",
            "pm25_atm_a_observed": "string",
            "pm25_atm_b_observed": "string",
        },
    )
    canonical = adapt_wide_atm_to_canonical(raw, timezone=timezone)
    return canonical, {
        "dataset_format": "wide_atm_ab",
        "channel_rule": "mean_of_both_observed_finite_nonnegative_atm_channels",
    }


def build_ml_features(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    mask: pd.DataFrame | None = None,
    raw_df: pd.DataFrame | None = None,
    allow_missing_features: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """Create flattened causal 24-hour feature windows keyed by target time.

    Returns ``X`` and ``y`` indexed by ``(sensor_id, target_timestamp)``. Any
    non-hourly input window is excluded rather than bridged. Missing feature
    values are retained only when ``allow_missing_features`` is enabled.
    """
    cfg = load_classical_config(config)
    validate_processed_data(df, stage="imputed", allow_extra_columns=True, allow_empty=True)
    target_source = df if raw_df is None else raw_df
    validate_processed_data(target_source, stage="raw", allow_extra_columns=True)
    feature_names = tuple(str(name) for name in cfg["features"])
    missing_features = [name for name in feature_names if name not in df.columns]
    if missing_features:
        raise ValueError(f"Configured Member 3 features are absent from data: {missing_features}")
    if mask is not None:
        validate_mask_alignment(target_source, mask)
        mask_keys = pd.MultiIndex.from_frame(
            mask[["sensor_id", "timestamp"]].assign(
                sensor_id=mask["sensor_id"].astype("string")
            )
        )
        if mask_keys.has_duplicates:
            raise ValueError("Mask contains duplicate sensor/timestamp keys.")
        mask_lookup = pd.Series(
            mask["artificially_masked"].astype(bool).to_numpy(),
            index=mask_keys,
        )
    else:
        mask_lookup = None

    lookback = int(cfg["lookback_hours"])
    horizon = int(cfg["horizon_hours"])
    step = pd.Timedelta(cfg["frequency"])
    rows: list[np.ndarray] = []
    targets: list[float] = []
    sensors: list[str] = []
    target_times: list[pd.Timestamp] = []

    feature_sensor_ids = set(df["sensor_id"].astype("string"))
    target_sensor_ids = set(target_source["sensor_id"].astype("string"))
    if not feature_sensor_ids.issubset(target_sensor_ids):
        raise ValueError("Imputed feature data contains sensors absent from raw target data.")

    for sensor_id, target_sensor_df in target_source.groupby("sensor_id", sort=True):
        ordered_targets = target_sensor_df.sort_values(
            "timestamp", kind="mergesort"
        ).reset_index(drop=True)
        timestamps = pd.DatetimeIndex(ordered_targets["timestamp"])
        values = np.full(
            (len(ordered_targets), len(feature_names)),
            np.nan,
            dtype=np.float64,
        )
        sensor_features = df.loc[
            df["sensor_id"].astype("string") == str(sensor_id)
        ].sort_values("timestamp", kind="mergesort")
        if not sensor_features.empty:
            feature_positions = timestamps.get_indexer(sensor_features["timestamp"])
            if (feature_positions < 0).any():
                raise ValueError(
                    f"Imputed data contains timestamps absent from raw sensor {sensor_id!r}."
                )
            raw_observed = ordered_targets["pm25_observed"].to_numpy(dtype=bool)
            raw_observed_at_features = raw_observed[feature_positions]
            if not np.array_equal(
                sensor_features["pm25_observed"].to_numpy(dtype=bool),
                raw_observed_at_features,
            ):
                raise ValueError(
                    f"Imputed data changed pm25_observed for sensor {sensor_id!r}."
                )
            values[feature_positions] = sensor_features[
                list(feature_names)
            ].to_numpy(dtype=np.float64, copy=True)

        target_values = ordered_targets["pm25"].to_numpy(dtype=np.float64, copy=False)
        original_observed = ordered_targets["pm25_observed"].to_numpy(
            dtype=bool, copy=False
        )
        for target_pos in range(lookback + horizon - 1, len(ordered_targets)):
            window_end = target_pos - horizon
            window_start = window_end - lookback + 1
            input_times = timestamps[window_start : window_end + 1]
            target_time = timestamps[target_pos]
            if len(input_times) != lookback:
                continue
            if not np.all(np.diff(input_times.asi8) == step.value):
                continue
            if target_time - input_times[-1] != step * horizon:
                continue
            window = values[window_start : window_end + 1]
            if window.shape != (lookback, len(feature_names)):
                continue
            if not allow_missing_features and not np.isfinite(window).all():
                continue
            target_value = target_values[target_pos]
            if not original_observed[target_pos] or not np.isfinite(target_value):
                continue
            if mask_lookup is not None:
                key = (str(sensor_id), target_time)
                is_masked = mask_lookup.get(key)
                if is_masked is None:
                    raise ValueError(f"Mask is missing target key {key!r}.")
            rows.append(window.reshape(-1))
            targets.append(float(target_value))
            sensors.append(str(sensor_id))
            target_times.append(target_time)

    lag_features = [
        f"{feature}_lag_{lag}"
        for lag in range(lookback, 0, -1)
        for feature in feature_names
    ]
    index = pd.MultiIndex.from_arrays(
        [pd.Series(sensors, dtype="string"), target_times],
        names=["sensor_id", "target_timestamp"],
    )
    X = pd.DataFrame(
        np.asarray(rows, dtype=np.float32).reshape(len(rows), len(lag_features)),
        index=index,
        columns=lag_features,
    )
    y = pd.Series(np.asarray(targets, dtype=np.float64), index=index, name="pm25")
    return X, y


def build_target_timestamp_spine(
    raw_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> pd.DatetimeIndex:
    """Build the complete shared hourly target-time spine from the raw study span."""
    cfg = load_classical_config(config)
    validate_processed_data(raw_df, stage="raw", allow_extra_columns=True)
    step = pd.Timedelta(cfg["frequency"])
    first = raw_df["timestamp"].min() + step * (
        int(cfg["lookback_hours"]) + int(cfg["horizon_hours"]) - 1
    )
    last = raw_df["timestamp"].max()
    if first > last:
        return pd.DatetimeIndex([], dtype=raw_df["timestamp"].dtype)
    return pd.date_range(first, last, freq=step)


def assign_chronological_split(
    metadata: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    reference_timestamps: pd.DatetimeIndex | None = None,
) -> pd.Series:
    """Assign one global chronological 80/20 split using target timestamps."""
    cfg = load_classical_config(config)
    if not {"sensor_id", "target_timestamp"}.issubset(metadata.columns):
        raise ValueError("Split metadata requires sensor_id and target_timestamp.")
    if metadata.empty:
        return pd.Series([], index=metadata.index, dtype="string", name="split")
    fraction = float(cfg["split"]["train_fraction"])
    if not math.isclose(fraction + float(cfg["split"]["test_fraction"]), 1.0, abs_tol=1e-8):
        raise ValueError("Chronological train and test fractions must sum to 1.")
    timestamps = (
        pd.DatetimeIndex(reference_timestamps)
        if reference_timestamps is not None
        else pd.DatetimeIndex(metadata["target_timestamp"].unique()).sort_values()
    )
    if timestamps.has_duplicates or timestamps.isna().any():
        raise ValueError("Reference timestamps must be unique and non-null.")
    n_train = int(np.floor(len(timestamps) * fraction))
    if n_train < 1 or n_train >= len(timestamps):
        raise ValueError("Not enough target timestamps to form both train and test splits.")
    cutoff = timestamps[n_train - 1]
    target_ts = metadata["target_timestamp"]
    return pd.Series(
        np.where(target_ts <= cutoff, "train", "test"),
        index=metadata.index,
        dtype="string",
        name="split",
    )


def _masked_target_flags(metadata: pd.DataFrame, mask: pd.DataFrame) -> np.ndarray:
    keys = pd.MultiIndex.from_frame(
        mask[["sensor_id", "timestamp"]].assign(
            sensor_id=mask["sensor_id"].astype("string")
        )
    )
    lookup = pd.Series(
        mask["artificially_masked"].to_numpy(dtype=bool, copy=False),
        index=keys,
    )
    target_keys = pd.MultiIndex.from_arrays(
        [
            metadata["sensor_id"].astype("string"),
            metadata["target_timestamp"],
        ],
        names=["sensor_id", "timestamp"],
    )
    aligned = lookup.reindex(target_keys)
    if aligned.isna().any():
        raise ValueError("Missingness mask does not cover all raw-observed targets.")
    return aligned.to_numpy(dtype=bool)


def make_time_ordered_folds(
    metadata: pd.DataFrame,
    train_positions: Sequence[int],
    *,
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build expanding chronological folds over unique training target times."""
    positions = np.asarray(train_positions, dtype=np.int64)
    if n_splits != 5:
        raise ValueError("Member 3 contract requires exactly five time-ordered folds.")
    train_times = pd.DatetimeIndex(
        metadata.iloc[positions]["target_timestamp"].unique()
    ).sort_values()
    if len(train_times) <= n_splits:
        raise ValueError("Training data needs more than five unique timestamps for five folds.")
    splitter = TimeSeriesSplit(n_splits=n_splits)
    timestamps = metadata["target_timestamp"].to_numpy()
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for fit_time_pos, val_time_pos in splitter.split(train_times):
        fit_times = train_times[fit_time_pos]
        val_times = train_times[val_time_pos]
        fit_positions = positions[np.isin(timestamps[positions], fit_times.to_numpy())]
        val_positions = positions[np.isin(timestamps[positions], val_times.to_numpy())]
        if len(fit_positions) == 0 or len(val_positions) == 0:
            raise ValueError("A time-ordered CV fold has an empty train or validation section.")
        if metadata.iloc[fit_positions]["target_timestamp"].max() >= metadata.iloc[
            val_positions
        ]["target_timestamp"].min():
            raise AssertionError("CV fold timestamps overlap or are out of chronological order.")
        folds.append((fit_positions, val_positions))
    return folds


def _new_estimator(model_name: str, params: dict[str, Any], seed: int) -> Any:
    if model_name == "rf":
        return RandomForestRegressor(random_state=seed, **params)
    if model_name == "xgboost":
        return XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=seed,
            verbosity=0,
            **params,
        )
    raise ValueError(f"Unsupported classical model {model_name!r}.")


def _fit_xgboost(
    model: XGBRegressor,
    X_train: pd.DataFrame | np.ndarray,
    y_train_log: np.ndarray,
    *,
    X_validation: pd.DataFrame | np.ndarray,
    y_validation_log: np.ndarray,
    early_stopping_rounds: int,
) -> XGBRegressor:
    model.set_params(early_stopping_rounds=int(early_stopping_rounds))
    model.fit(
        X_train,
        y_train_log,
        eval_set=[(X_validation, y_validation_log)],
        verbose=False,
    )
    return model


def train_rf(
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    config: dict[str, Any] | None = None,
    *,
    log_transform: bool = True,
) -> RandomForestRegressor:
    """Fit a Random Forest using log1p or original-scale PM2.5 targets."""
    cfg = load_classical_config(config)
    values = np.asarray(y_train, dtype=np.float64)
    if values.ndim != 1 or len(values) != len(X_train) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("y_train must be a finite, non-negative 1D target aligned with X_train.")
    model = _new_estimator("rf", dict(cfg["rf"]["params"]), int(cfg["seed"]))
    model.fit(X_train, np.log1p(values) if log_transform else values)
    return model


def train_xgboost(
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    config: dict[str, Any] | None = None,
    *,
    X_validation: pd.DataFrame | np.ndarray,
    y_validation: pd.Series | np.ndarray,
    log_transform: bool = True,
) -> XGBRegressor:
    """Fit XGBoost with an early-stopping validation set from training data."""
    cfg = load_classical_config(config)
    train_values = np.asarray(y_train, dtype=np.float64)
    val_values = np.asarray(y_validation, dtype=np.float64)
    if (
        train_values.ndim != 1
        or val_values.ndim != 1
        or len(train_values) != len(X_train)
        or len(val_values) != len(X_validation)
        or not np.isfinite(train_values).all()
        or not np.isfinite(val_values).all()
        or (train_values < 0).any()
        or (val_values < 0).any()
    ):
        raise ValueError("XGBoost train/validation targets must be aligned, finite, and non-negative.")
    model = _new_estimator("xgboost", dict(cfg["xgboost"]["params"]), int(cfg["seed"]))
    return _fit_xgboost(
        model,
        X_train,
        np.log1p(train_values) if log_transform else train_values,
        X_validation=X_validation,
        y_validation_log=np.log1p(val_values) if log_transform else val_values,
        early_stopping_rounds=int(cfg["early_stopping"]["rounds"]),
    )


def predict_model(model: Any, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Return the fitted model's raw output (log scale if trained on log1p)."""
    return np.asarray(model.predict(X), dtype=np.float64)


def software_versions() -> dict[str, str]:
    """Return the Python and library versions of the current environment."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
    }


def _inverse_log_prediction(
    prediction: np.ndarray,
    smearing_factor: float,
    *,
    log_transform: bool = True,
) -> np.ndarray:
    values = np.asarray(prediction, dtype=np.float64)
    if log_transform:
        values = np.exp(values) * smearing_factor - 1.0
    prediction = values
    return np.maximum(prediction, 0.0)


def _duan_smearing_factor(y_true: np.ndarray, y_pred_log: np.ndarray) -> float:
    residuals = np.log1p(np.asarray(y_true, dtype=np.float64)) - np.asarray(
        y_pred_log, dtype=np.float64
    )
    factor = float(np.mean(np.exp(residuals)))
    if not np.isfinite(factor) or factor <= 0.0:
        raise ValueError("Duan smearing factor must be finite and positive.")
    return factor


def _fit_predict_fold(
    model_name: str,
    params: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    fit_positions: np.ndarray,
    validation_positions: np.ndarray,
    *,
    config: dict[str, Any],
    log_transform: bool = True,
) -> tuple[float, dict[str, Any]]:
    fit_x, val_x = X.iloc[fit_positions], X.iloc[validation_positions]
    fit_y = y.iloc[fit_positions].to_numpy(dtype=np.float64)
    val_y = y.iloc[validation_positions].to_numpy(dtype=np.float64)
    model_config = _merge_dicts(
        config,
        {model_name: {"params": params}},
    )
    if model_name == "rf":
        model = train_rf(fit_x, fit_y, model_config, log_transform=log_transform)
    else:
        model = train_xgboost(
            fit_x,
            fit_y,
            model_config,
            X_validation=val_x,
            y_validation=val_y,
            log_transform=log_transform,
        )
    smear = (
        _duan_smearing_factor(fit_y, predict_model(model, fit_x))
        if log_transform
        else 1.0
    )
    val_pred = _inverse_log_prediction(
        predict_model(model, val_x), smear, log_transform=log_transform
    )
    rmse = float(np.sqrt(mean_squared_error(val_y, val_pred)))
    return rmse, {
        "smearing_factor": smear,
        "best_iteration": getattr(model, "best_iteration", None),
    }


def _tune_or_score(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    config: dict[str, Any],
    *,
    tune: bool,
    log_transform: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame]:
    if tune:
        param_sets = list(ParameterGrid(config[model_name]["grid"]))
    else:
        param_sets = [dict(config[model_name]["params"])]

    result_rows: list[dict[str, Any]] = []
    best_params: dict[str, Any] | None = None
    best_mean = float("inf")
    for candidate_id, params in enumerate(param_sets):
        fold_scores: list[float] = []
        for fold_id, (fit_positions, val_positions) in enumerate(folds, start=1):
            rmse, _ = _fit_predict_fold(
                model_name,
                dict(params),
                X,
                y,
                fit_positions,
                val_positions,
                config=config,
                log_transform=log_transform,
            )
            fold_scores.append(rmse)
            result_rows.append(
                {
                    "model": model_name,
                    "candidate_id": candidate_id,
                    "fold": fold_id,
                    "params_json": json.dumps(params, sort_keys=True),
                    "RMSE": rmse,
                    "fit_max_target_timestamp": str(
                        X.index.get_level_values("target_timestamp")[fit_positions].max()
                    ),
                    "validation_min_target_timestamp": str(
                        X.index.get_level_values("target_timestamp")[val_positions].min()
                    ),
                    "validation_max_target_timestamp": str(
                        X.index.get_level_values("target_timestamp")[val_positions].max()
                    ),
                }
            )
        mean_rmse = float(np.mean(fold_scores))
        if mean_rmse < best_mean:
            best_mean = mean_rmse
            best_params = dict(params)
    if best_params is None:
        raise ValueError(f"No candidate parameters were evaluated for {model_name}.")
    return best_params, pd.DataFrame(result_rows)


def _final_fit(
    model_name: str,
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: dict[str, Any],
    *,
    log_transform: bool = True,
) -> tuple[Any, float, dict[str, Any]]:
    target = y_train.to_numpy(dtype=np.float64)
    model_config = _merge_dicts(
        config,
        {model_name: {"params": params}},
    )
    if model_name == "rf":
        model = train_rf(
            X_train, target, model_config, log_transform=log_transform
        )
        early_stop = None
    else:
        n_times = len(pd.DatetimeIndex(X_train.index.get_level_values("target_timestamp")).unique())
        val_count = max(1, int(math.ceil(n_times * float(config["early_stopping"]["validation_fraction"]))))
        if n_times <= val_count:
            raise ValueError("Insufficient training timestamps for XGBoost early stopping.")
        ordered_times = pd.DatetimeIndex(
            X_train.index.get_level_values("target_timestamp").unique()
        ).sort_values()
        validation_times = ordered_times[-val_count:]
        all_times = X_train.index.get_level_values("target_timestamp")
        val_mask = np.asarray(all_times.isin(validation_times), dtype=bool)
        fit_mask = ~val_mask
        if not fit_mask.any() or not val_mask.any():
            raise ValueError("XGBoost early-stopping split must have non-empty train and validation.")
        model = train_xgboost(
            X_train.loc[fit_mask],
            target[fit_mask],
            model_config,
            X_validation=X_train.loc[val_mask],
            y_validation=target[val_mask],
            log_transform=log_transform,
        )
        early_stop = {
            "fit_samples": int(fit_mask.sum()),
            "validation_samples": int(val_mask.sum()),
            "validation_start": str(validation_times.min()),
            "validation_end": str(validation_times.max()),
        }

    if log_transform:
        # Smearing is estimated exclusively from rows in the chronological training split.
        log_predictions = predict_model(model, X_train)
        smear = _duan_smearing_factor(target, log_predictions)
    else:
        smear = 1.0
    return model, smear, {
        "smearing_factor": smear,
        "best_iteration": getattr(model, "best_iteration", None),
        "early_stopping_split": early_stop,
    }


def _create_predictions(
    metadata: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    model_name: str,
    imputation: str,
    availability: float,
    run_seed: int,
    split: str,
) -> pd.DataFrame:
    if len(metadata) != len(y_true) or len(y_true) != len(y_pred):
        raise ValueError("Prediction metadata and target lengths do not match.")
    target_ts = pd.DatetimeIndex(metadata["target_timestamp"])
    input_ts = target_ts - pd.Timedelta(hours=1)
    return pd.DataFrame(
        {
            "timestamp": input_ts,
            "target_timestamp": target_ts,
            "sensor_id": metadata["sensor_id"].astype("string").to_numpy(),
            "y_true": np.asarray(y_true, dtype=np.float64),
            "y_pred": np.asarray(y_pred, dtype=np.float64),
            "model": model_name,
            "imputation": imputation,
            "availability": float(availability),
            "run_seed": int(run_seed),
            "split": split,
            "scale": "original",
        },
        columns=list(PREDICTION_COLUMNS),
    )


def _compute_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    if predictions.empty:
        raise ValueError("Cannot calculate metrics without test predictions.")
    rows: list[dict[str, Any]] = []
    for model_name, group in predictions.groupby("model", sort=True):
        true = group["y_true"].to_numpy(dtype=np.float64)
        pred = group["y_pred"].to_numpy(dtype=np.float64)
        rows.append(
            {
                "model": model_name,
                "imputation": group["imputation"].iloc[0],
                "availability": float(group["availability"].iloc[0]),
                "run_seed": int(group["run_seed"].iloc[0]),
                "split": "test",
                "MAE": float(mean_absolute_error(true, pred)),
                "RMSE": float(np.sqrt(mean_squared_error(true, pred))),
                "R2": float(r2_score(true, pred)),
                "n_samples": len(group),
            }
        )
    return pd.DataFrame(rows, columns=list(METRIC_COLUMNS))


def run_classical_experiment(
    raw_df: pd.DataFrame,
    *,
    availability: float = 0.9,
    imputation: str = "none",
    mask_seed: int = 42,
    run_seed: int = 42,
    models: Sequence[str] = CLASSICAL_MODELS,
    config: dict[str, Any] | None = None,
    tune: bool = False,
    cross_validate: bool = True,
    allow_missing_features: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run a shared-mask/imputation condition for RF and/or XGBoost."""
    started_at = time.perf_counter()
    if imputation not in VALID_IMPUTATION_METHODS:
        raise ValueError(f"Unsupported imputation={imputation!r}.")
    selected_models = tuple(str(model).lower() for model in models)
    if not selected_models or any(model not in CLASSICAL_MODELS for model in selected_models):
        raise ValueError(f"models must be a non-empty subset of {CLASSICAL_MODELS}.")
    validate_processed_data(raw_df, stage="raw", allow_extra_columns=True)

    cfg = load_classical_config(config)
    cfg["seed"] = int(run_seed)
    log_transform = cfg["transform"]["target"] == "log1p"

    def timed_step(label: str, operation: Callable[[], Any]) -> Any:
        if progress is not None:
            progress(f"START {label} | elapsed={time.perf_counter() - started_at:.1f}s")
        step_started = time.perf_counter()
        value = operation()
        if progress is not None:
            progress(
                f"DONE  {label} | step={time.perf_counter() - step_started:.1f}s "
                f"total={time.perf_counter() - started_at:.1f}s"
            )
        return value

    if tune and not cross_validate:
        raise ValueError("Hyperparameter tuning requires cross-validation.")
    shared_cfg, imputation_assumptions = _resolve_leakage_safe_imputation_config(
        imputation, load_config()
    )
    mask = timed_step(
        "generate missingness mask",
        lambda: generate_missing_mask(
            raw_df,
            availability=float(availability),
            seed=int(mask_seed),
            config=shared_cfg,
        ),
    )
    masked_df = timed_step(
        "apply missingness mask", lambda: apply_missing_mask(raw_df, mask)
    )
    imputed_df, imputation_meta = timed_step(
        f"{imputation} imputation",
        lambda: impute_pm25_with_diagnostics(
            masked_df,
            method=imputation,
            config=shared_cfg,
        ),
    )
    X, y = timed_step(
        "build feature windows",
        lambda: build_ml_features(
            imputed_df,
            cfg,
            mask=mask,
            raw_df=raw_df,
            allow_missing_features=allow_missing_features,
        ),
    )
    if X.empty:
        raise ValueError("No complete causal target windows remain after preprocessing.")
    candidate_target_windows = sum(
        max(
            0,
            len(sensor_rows) - int(cfg["lookback_hours"]) - int(cfg["horizon_hours"]) + 1,
        )
        for _, sensor_rows in raw_df.groupby("sensor_id", sort=False)
    )
    dropped_target_windows = candidate_target_windows - len(X)
    if dropped_target_windows < 0:
        raise AssertionError("Retained target windows exceed the number of candidates.")

    metadata = X.index.to_frame(index=False)
    metadata["sensor_id"] = metadata["sensor_id"].astype("string")
    split_cfg = _merge_dicts(cfg, {"split": {"train_fraction": 0.8, "test_fraction": 0.2}})
    split = timed_step(
        "assign chronological split",
        lambda: assign_chronological_split(
            metadata,
            split_cfg,
            reference_timestamps=build_target_timestamp_spine(raw_df, cfg),
        ),
    )
    masked_targets = _masked_target_flags(metadata, mask)
    train_mask = (split == "train").to_numpy(dtype=bool)
    test_mask = (split == "test").to_numpy(dtype=bool)
    masked_train_targets = train_mask & masked_targets
    train_positions = np.flatnonzero(train_mask & ~masked_targets)
    test_positions = np.flatnonzero(test_mask)
    if len(train_positions) == 0 or len(test_positions) == 0:
        raise ValueError("Chronological split produced an empty train or test set.")
    folds = (
        make_time_ordered_folds(
            metadata,
            train_positions,
            n_splits=int(cfg["cross_validation"]["n_splits"]),
        )
        if cross_validate
        else []
    )
    if not cross_validate and progress is not None:
        progress(f"CV skipped | elapsed={time.perf_counter() - started_at:.1f}s")

    predictions: list[pd.DataFrame] = []
    cv_frames: list[pd.DataFrame] = []
    model_results: dict[str, Any] = {}
    for model_name in selected_models:
        if cross_validate:
            best_params, cv_results = timed_step(
                f"{model_name} cross-validation",
                lambda: _tune_or_score(
                    model_name,
                    X,
                    y,
                    folds,
                    cfg,
                    tune=tune,
                    log_transform=log_transform,
                ),
            )
            cv_frames.append(cv_results)
        else:
            best_params = dict(cfg[model_name]["params"])
        model, smear, fit_meta = timed_step(
            f"fit {model_name}",
            lambda: _final_fit(
                model_name,
                best_params,
                X.iloc[train_positions],
                y.iloc[train_positions],
                cfg,
                log_transform=log_transform,
            ),
        )
        test_predictions = timed_step(
            f"predict {model_name}",
            lambda: _inverse_log_prediction(
                predict_model(model, X.iloc[test_positions]),
                smear,
                log_transform=log_transform,
            ),
        )
        test_metadata = metadata.iloc[test_positions].reset_index(drop=True)
        predictions.append(
            _create_predictions(
                test_metadata,
                y.iloc[test_positions].to_numpy(dtype=np.float64),
                test_predictions,
                model_name=model_name,
                imputation=imputation,
                availability=availability,
                run_seed=run_seed,
                split="test",
            )
        )
        model_results[model_name] = {
            "best_params": best_params,
            "cross_validation_mean_rmse": (
                float(
                    cv_results.loc[
                        cv_results["params_json"]
                        == json.dumps(best_params, sort_keys=True),
                        "RMSE",
                    ].mean()
                )
                if cross_validate
                else None
            ),
            "cross_validation_folds": len(folds),
            **fit_meta,
        }

    all_predictions = pd.concat(predictions, ignore_index=True)
    cv_table = (
        pd.concat(cv_frames, ignore_index=True)
        if cv_frames
        else pd.DataFrame(
            columns=[
                "model",
                "candidate_id",
                "fold",
                "params_json",
                "RMSE",
                "fit_max_target_timestamp",
                "validation_min_target_timestamp",
                "validation_max_target_timestamp",
            ]
        )
    )
    split_times = metadata["target_timestamp"]
    split_info = {
        "train_samples": int(len(train_positions)),
        "test_samples": int(len(test_positions)),
        "train_max_target_timestamp": str(split_times.iloc[train_positions].max()),
        "test_min_target_timestamp": str(split_times.iloc[test_positions].min()),
        "has_temporal_overlap": bool(
            split_times.iloc[train_positions].max() >= split_times.iloc[test_positions].min()
        ),
    }
    if split_info["has_temporal_overlap"]:
        raise AssertionError("Chronological train and test target times overlap.")

    return {
        "predictions": all_predictions,
        "metrics": _compute_metrics(all_predictions),
        "cv_results": cv_table,
        "mask": mask,
        "imputation_diagnostics": imputation_meta,
        "models": model_results,
        "split": split_info,
        "sequence_count": int(len(X)),
        "candidate_target_windows": int(candidate_target_windows),
        "dropped_target_windows": int(dropped_target_windows),
        "imputation_rows_removed": int(imputation_meta.get("rows_removed", 0)),
        "dataset_rows": int(len(raw_df)),
        "configuration": cfg,
        "imputation_configuration": shared_cfg["missingness"]["imputation"][imputation],
        "imputation_assumptions": imputation_assumptions,
        "masked_train_targets_excluded": int(masked_train_targets.sum()),
        "masked_test_targets_included": int((test_mask & masked_targets).sum()),
        "kriging_fit_scope": (
            "per_timestamp_ols" if imputation == "kriging" else None
        ),
        "mask_seed": int(mask_seed),
        "run_seed": int(run_seed),
        "availability": float(availability),
        "imputation": imputation,
        "tuned": bool(tune),
        "cross_validation_skipped": not cross_validate,
        "log_transform": log_transform,
        "native_missing_features": allow_missing_features,
        "elapsed_seconds": float(time.perf_counter() - started_at),
    }


def save_classical_experiment(
    result: dict[str, Any],
    output_dir: str | Path,
    *,
    dataset_provenance: dict[str, Any] | None = None,
    is_synthetic: bool = False,
) -> Path:
    """Persist prediction, metric, CV, and run metadata artifacts."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    result["predictions"].to_csv(destination / "predictions.csv", index=False)
    result["metrics"].to_csv(destination / "metrics.csv", index=False)
    result["cv_results"].to_csv(destination / "cv_results.csv", index=False)
    manifest = {
        "status": "completed",
        "workstream": "Member 3 traditional machine learning",
        "is_synthetic": bool(is_synthetic),
        "synthetic_disclaimer": (
            "Software integration only; not research results." if is_synthetic else None
        ),
        "dataset_provenance": dataset_provenance or {},
        "configuration": result["configuration"],
        "mask_seed": result["mask_seed"],
        "run_seed": result["run_seed"],
        "availability": result["availability"],
        "imputation": result["imputation"],
        "tuned": result["tuned"],
        "cross_validation_skipped": result["cross_validation_skipped"],
        "log_transform": result["log_transform"],
        "native_missing_features": result["native_missing_features"],
        "sequence_count": result["sequence_count"],
        "candidate_target_windows": result["candidate_target_windows"],
        "dropped_target_windows": result["dropped_target_windows"],
        "imputation_rows_removed": result["imputation_rows_removed"],
        "elapsed_seconds": result["elapsed_seconds"],
        "split": result["split"],
        "model_results": result["models"],
        "imputation_diagnostics": result["imputation_diagnostics"],
        "imputation_configuration": result["imputation_configuration"],
        "imputation_assumptions": result["imputation_assumptions"],
        "prediction_rows": int(len(result["predictions"])),
        "masked_train_targets_excluded": result["masked_train_targets_excluded"],
        "masked_test_targets_included": result["masked_test_targets_included"],
        "kriging_fit_scope": result["kriging_fit_scope"],
        "strict_test_leakage_free": not result["split"]["has_temporal_overlap"],
        "run_signature": result.get("run_signature"),
        "software_versions": software_versions(),
    }
    (destination / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return destination
