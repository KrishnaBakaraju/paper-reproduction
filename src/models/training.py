"""Training pipeline utilities for Member 4 deep-learning models.

Stage 1 covers leakage-free data preparation:
- Per-sensor deterministic chronological splitting (default 72% / 8% / 20%).
- Train-only global feature standardization preserving 3D sequence shapes.
- Train-only PM2.5 target transformation (configurable ``log1p``), inverse
  transformation, and Duan's (1983) smearing estimator in log space.

Stage 2 covers single-model training, checkpointing, inference, and alignment:
- ``train_deep_learning_model`` for ``cnn``, ``lstm``, and ``lstm_am``.
- ``predict_model`` (shared contract interface) and ``predict_original_units``.
- ``format_predictions`` and ``align_predictions_by_key`` emitting the 11-column
  contract prediction schema keyed by ``(sensor_id, target_timestamp)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf

from src.common.config import get_project_root, load_yaml
from src.models.cnn import DEFAULT_CNN_CONFIG, build_cnn
from src.models.lstm import DEFAULT_LSTM_CONFIG, build_lstm
from src.models.lstm_attention import DEFAULT_LSTM_AM_CONFIG, build_lstm_attention


DEFAULT_TRAINING_CONFIG: dict[str, Any] = {
    "seed": 42,
    "split": {
        "strategy": "chronological",
        "boundary_mode": "global_timestamp",
        "train_fraction": 0.72,
        "val_fraction": 0.08,
        "test_fraction": 0.20,
    },
    "scaling": {
        "method": "standard",
        "scope": "global",
    },
    "transform": {
        "pm25_target": "log1p",
        "target_scaling": "none",
        "apply_duan_smearing": True,
    },
    "training": {
        "missing_validation_policy": "error",
        "shuffle_train_batches": True,
        "checkpoint_filename_template": "{model_name}_seed{seed}_best.keras",
        "overwrite_checkpoints": False,
    },
}

SPLIT_LABELS: tuple[str, ...] = ("train", "validation", "test")
VALID_SPLIT_STRATEGIES: tuple[str, ...] = ("chronological",)
VALID_SPLIT_BOUNDARY_MODES: tuple[str, ...] = ("global_timestamp", "per_sensor_count")
VALID_SCALING_METHODS: tuple[str, ...] = ("standard",)
VALID_SCALING_SCOPES: tuple[str, ...] = ("global",)
VALID_TARGET_TRANSFORMS: tuple[str, ...] = ("log1p", "none")
VALID_TARGET_SCALING: tuple[str, ...] = ("none", "standard")
VALID_DL_MODELS: tuple[str, ...] = ("cnn", "lstm", "lstm_am")
VALID_MISSING_VALIDATION_POLICIES: tuple[str, ...] = (
    "error",
    "train_without_early_stopping",
)
VALID_IMPUTATION_LABELS: tuple[str, ...] = ("none", "mean", "knn", "kriging")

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


def _resolve_section_config(
    section: str,
    config: dict[str, Any] | None,
) -> dict[str, Any]:
    """Merge hardcoded defaults, configs/models.yaml, and caller overrides for a section."""
    merged = deepcopy(DEFAULT_TRAINING_CONFIG[section])
    models_yaml = get_project_root() / "configs" / "models.yaml"
    if models_yaml.exists():
        loaded = load_yaml(models_yaml)
        yaml_section = loaded.get("models", {}).get(section)
        if isinstance(yaml_section, dict):
            merged.update(yaml_section)

    if isinstance(config, dict):
        override: Any = None
        if "models" in config and isinstance(config["models"], dict):
            override = config["models"].get(section)
        elif section in config and isinstance(config[section], dict):
            override = config[section]
        elif any(k in merged for k in config):
            override = config
        if isinstance(override, dict):
            merged.update(override)
    return merged


def _compute_per_sensor_counts(
    n: int,
    train_fraction: float,
    val_fraction: float,
) -> tuple[int, int, int]:
    """Compute contiguous (n_train, n_val, n_test) counts for a sensor of size ``n``.

    Small-sensor / small-dataset rules:
    - ``n == 0``: ``(0, 0, 0)``
    - ``n == 1``: ``(1, 0, 0)`` (single sample assigned to train)
    - ``n == 2``: ``(1, 0, 1)`` (minimum train + test; validation omitted)
    - ``n >= 3``: cumulative floor boundaries ``floor(train_fraction * n)`` and
      ``floor((train_fraction + val_fraction) * n)``, bounded so train and test
      each keep at least 1 sample, and validation keeps at least 1 sample whenever
      ``val_fraction > 0``.
    """
    if n <= 0:
        return 0, 0, 0
    if n == 1:
        return 1, 0, 0
    if n == 2:
        return 1, 0, 1

    if val_fraction > 0.0:
        n_train = max(1, min(n - 2, int(np.floor(train_fraction * n))))
        val_end = max(n_train + 1, min(n - 1, int(np.floor((train_fraction + val_fraction) * n))))
        n_val = val_end - n_train
    else:
        n_train = max(1, min(n - 1, int(np.floor(train_fraction * n))))
        n_val = 0

    n_test = n - n_train - n_val
    return n_train, n_val, n_test


def _extract_split_step(config: dict[str, Any] | None) -> pd.Timedelta | None:
    """Return configured elapsed step if explicitly provided, else None."""
    if not isinstance(config, dict):
        return None
    raw_freq: Any = None
    data_cfg = config.get("data")
    if isinstance(data_cfg, dict) and data_cfg.get("frequency"):
        raw_freq = data_cfg["frequency"]
    elif config.get("frequency"):
        raw_freq = config["frequency"]
    if raw_freq is None:
        return None
    step = pd.Timedelta(str(raw_freq))
    if step <= pd.Timedelta(0):
        raise ValueError(f"Configured frequency must be positive, got {raw_freq!r}.")
    return step


def _parse_and_validate_reference_timestamps(
    reference_timestamps: pd.DatetimeIndex | pd.Series | Sequence[pd.Timestamp],
    meta_ts: pd.Series,
    *,
    configured_step: pd.Timedelta | None,
) -> pd.DatetimeIndex:
    """Validate supplied reference_timestamps spine and normalize UTC instants if tz-aware."""
    if isinstance(reference_timestamps, (str, bytes, dict)):
        raise ValueError(
            f"reference_timestamps must be a sequence/index of timestamps, got {type(reference_timestamps).__name__}."
        )
    if not isinstance(reference_timestamps, (pd.DatetimeIndex, pd.Series)):
        items = list(reference_timestamps)
        if any(isinstance(x, (bool, int, float, np.number)) for x in items):
            raise ValueError(
                "reference_timestamps must contain timestamp values, not plain numeric or boolean values."
            )
    elif isinstance(reference_timestamps, pd.Series) and not pd.api.types.is_datetime64_any_dtype(
        reference_timestamps.dtype
    ):
        if reference_timestamps.map(lambda x: isinstance(x, (bool, int, float, np.number))).any():
            raise ValueError(
                "reference_timestamps Series must contain timestamp values, not numeric values."
            )

    try:
        ref_idx = pd.DatetimeIndex(reference_timestamps)
    except Exception as exc:
        raise ValueError(f"Invalid reference_timestamps values: {exc}") from exc

    if len(ref_idx) == 0:
        raise ValueError("reference_timestamps cannot be empty when metadata is non-empty.")
    if ref_idx.isna().any():
        raise ValueError("reference_timestamps must not contain NaT values.")

    meta_is_tz = isinstance(meta_ts.dtype, pd.DatetimeTZDtype)
    ref_is_tz = isinstance(ref_idx.dtype, pd.DatetimeTZDtype)
    if meta_is_tz != ref_is_tz:
        raise ValueError(
            "Incompatible timezone awareness between metadata['target_timestamp'] "
            f"({'timezone-aware' if meta_is_tz else 'timezone-naive'}) and "
            f"reference_timestamps ({'timezone-aware' if ref_is_tz else 'timezone-naive'})."
        )

    ref_cmp = ref_idx.tz_convert("UTC") if ref_is_tz else ref_idx
    if ref_cmp.has_duplicates:
        raise ValueError("reference_timestamps must not contain duplicate timestamps.")

    ref_sorted = ref_cmp.sort_values()
    if len(ref_sorted) >= 2:
        diffs = ref_sorted[1:] - ref_sorted[:-1]
        if configured_step is not None:
            if ((ref_sorted - ref_sorted[0]) % configured_step != pd.Timedelta(0)).any():
                raise ValueError(
                    f"reference_timestamps are not aligned to configured step {configured_step}."
                )
            expected_len = int((ref_sorted[-1] - ref_sorted[0]) // configured_step) + 1
            if len(ref_sorted) != expected_len:
                raise ValueError(
                    "reference_timestamps must form a complete continuous elapsed-time grid "
                    f"(expected {expected_len} steps between endpoints, got {len(ref_sorted)})."
                )
        else:
            min_diff = diffs.min()
            if min_diff <= pd.Timedelta(0) or not bool((diffs == min_diff).all()):
                raise ValueError(
                    "reference_timestamps must form a complete uniform elapsed-time grid without gaps."
                )

    meta_cmp = meta_ts.dt.tz_convert("UTC") if meta_is_tz else meta_ts
    if meta_cmp.min() < ref_sorted[0] or meta_cmp.max() > ref_sorted[-1]:
        raise ValueError(
            "reference_timestamps does not span all metadata target_timestamp values."
        )
    return ref_sorted


def assign_chronological_splits(
    metadata: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    reference_timestamps: pd.DatetimeIndex | pd.Series | Sequence[pd.Timestamp] | None = None,
) -> pd.Series:
    """Assign deterministic chronological train/validation/test labels.

    Supports two ``boundary_mode`` settings (configured under ``models.split``):
    - ``"global_timestamp"`` (default): derives shared elapsed-time cutoff
      timestamps ``t_train_end < t_val_end`` across all sensors from a continuous
      reference grid (supplied via ``reference_timestamps`` or verified continuous
      across ``metadata['target_timestamp']``). Never silently guesses a missing
      interval or compresses global cutoffs across shared missing-hour gaps.
    - ``"per_sensor_count"`` (legacy alternative): splits each sensor
      independently by its own sample count; may produce asynchronous calendar
      boundaries across sensors when missingness differs.
    """
    if not isinstance(metadata, pd.DataFrame):
        raise ValueError(f"metadata must be a DataFrame, got {type(metadata).__name__}.")

    required = ("sensor_id", "target_timestamp")
    missing = [col for col in required if col not in metadata.columns]
    if missing:
        raise ValueError(f"metadata is missing required columns: {missing}")

    if metadata["sensor_id"].isna().any() or metadata["target_timestamp"].isna().any():
        raise ValueError("metadata 'sensor_id' and 'target_timestamp' must not contain nulls.")

    if not pd.api.types.is_datetime64_any_dtype(metadata["target_timestamp"]):
        raise ValueError("metadata 'target_timestamp' must have a datetime64 dtype.")

    if metadata.duplicated(subset=["sensor_id", "target_timestamp"]).any():
        raise ValueError("metadata contains duplicate (sensor_id, target_timestamp) rows.")

    split_cfg = _resolve_section_config("split", config)
    strategy = str(split_cfg.get("strategy", "chronological")).lower()
    if strategy not in VALID_SPLIT_STRATEGIES:
        raise ValueError(
            f"Unsupported split strategy={strategy!r}; expected one of {VALID_SPLIT_STRATEGIES}."
        )

    boundary_mode = str(split_cfg.get("boundary_mode", "global_timestamp")).lower()
    if boundary_mode not in VALID_SPLIT_BOUNDARY_MODES:
        raise ValueError(
            f"Unsupported split boundary_mode={boundary_mode!r}; "
            f"expected one of {VALID_SPLIT_BOUNDARY_MODES}."
        )

    train_frac = float(split_cfg.get("train_fraction", 0.72))
    val_frac = float(split_cfg.get("val_fraction", 0.08))
    test_frac = float(split_cfg.get("test_fraction", 0.20))

    if not (0.0 < train_frac < 1.0) or not (0.0 <= val_frac < 1.0) or not (0.0 < test_frac < 1.0):
        raise ValueError(
            f"Invalid split fractions ({train_frac}, {val_frac}, {test_frac}); "
            "train/test must be in (0, 1) and val in [0, 1)."
        )
    if abs((train_frac + val_frac + test_frac) - 1.0) > 1e-6:
        raise ValueError(
            f"Split fractions must sum to 1.0, got {train_frac + val_frac + test_frac}."
        )

    if metadata.empty:
        return pd.Series([], index=metadata.index, dtype="string", name="split")

    if boundary_mode == "global_timestamp":
        meta_ts = metadata["target_timestamp"]
        meta_is_tz = isinstance(meta_ts.dtype, pd.DatetimeTZDtype)
        configured_step = _extract_split_step(config)

        if reference_timestamps is not None:
            unique_ts = _parse_and_validate_reference_timestamps(
                reference_timestamps,
                meta_ts,
                configured_step=configured_step,
            )
            ts_cmp = meta_ts.dt.tz_convert("UTC") if meta_is_tz else meta_ts
        else:
            ts_cmp = meta_ts.dt.tz_convert("UTC") if meta_is_tz else meta_ts
            unique_ts = pd.DatetimeIndex(ts_cmp).unique().sort_values()
            if len(unique_ts) >= 2:
                diffs = unique_ts[1:] - unique_ts[:-1]
                if configured_step is not None:
                    if ((unique_ts - unique_ts[0]) % configured_step != pd.Timedelta(0)).any():
                        raise ValueError(
                            f"metadata target_timestamp values are not aligned to configured step {configured_step}."
                        )
                    expected_len = int((unique_ts[-1] - unique_ts[0]) // configured_step) + 1
                    if len(unique_ts) != expected_len:
                        raise ValueError(
                            "metadata target_timestamp has shared missing timestamps and reference_timestamps "
                            "is None; cannot derive uncompressed global split boundaries without a complete reference spine."
                        )
                else:
                    min_diff = diffs.min()
                    if min_diff <= pd.Timedelta(0) or not bool((diffs == min_diff).all()):
                        raise ValueError(
                            "metadata target_timestamp has irregular gaps and reference_timestamps is None; "
                            "cannot derive global split boundaries without a complete continuous reference spine."
                        )

        n_ts = len(unique_ts)
        n_train_ts, n_val_ts, _ = _compute_per_sensor_counts(n_ts, train_frac, val_frac)
        t_train_end = unique_ts[n_train_ts - 1]
        t_val_end = unique_ts[n_train_ts + n_val_ts - 1] if n_val_ts > 0 else t_train_end

        labels_arr = np.full(len(metadata), "test", dtype=object)
        labels_arr[(ts_cmp <= t_train_end).to_numpy(dtype=bool)] = "train"
        if n_val_ts > 0:
            val_sel = ((ts_cmp > t_train_end) & (ts_cmp <= t_val_end)).to_numpy(dtype=bool)
            labels_arr[val_sel] = "validation"
        return pd.Series(labels_arr, index=metadata.index, dtype="string", name="split")

    labels = np.empty(len(metadata), dtype=object)
    sensor_series = metadata["sensor_id"].astype("string")
    pos_lookup = pd.Series(np.arange(len(metadata), dtype=np.int64), index=metadata.index)

    for sensor_id in sorted(sensor_series.unique().tolist()):
        sensor_rows = metadata.loc[sensor_series == sensor_id, ["target_timestamp"]]
        ordered = sensor_rows.sort_values("target_timestamp", kind="mergesort")
        n = len(ordered)
        n_train, n_val, _ = _compute_per_sensor_counts(n, train_frac, val_frac)

        ordered_pos = pos_lookup.loc[ordered.index].to_numpy(dtype=np.int64)
        labels[ordered_pos[:n_train]] = "train"
        if n_val > 0:
            labels[ordered_pos[n_train : n_train + n_val]] = "validation"
        labels[ordered_pos[n_train + n_val :]] = "test"

    return pd.Series(labels, index=metadata.index, dtype="string", name="split")


def audit_split_temporal_separation(
    metadata: pd.DataFrame,
    splits: pd.Series,
) -> dict[str, Any]:
    """Audit global wall-clock temporal separation across all sensors in ``splits``."""
    if len(metadata) != len(splits):
        raise ValueError("metadata and splits must have equal length.")
    if metadata.empty:
        return {
            "has_temporal_overlap": False,
            "warnings": [],
            "boundaries": {
                "train_max": None,
                "validation_min": None,
                "validation_max": None,
                "test_min": None,
            },
        }

    ts = metadata["target_timestamp"]
    train_ts = ts.loc[(splits == "train").to_numpy(dtype=bool)]
    val_ts = ts.loc[(splits == "validation").to_numpy(dtype=bool)]
    test_ts = ts.loc[(splits == "test").to_numpy(dtype=bool)]

    train_max = train_ts.max() if not train_ts.empty else None
    val_min = val_ts.min() if not val_ts.empty else None
    val_max = val_ts.max() if not val_ts.empty else None
    test_min = test_ts.min() if not test_ts.empty else None

    warnings: list[str] = []
    if train_max is not None and val_min is not None and train_max >= val_min:
        warnings.append(
            f"TEMPORAL_SPLIT_OVERLAP: max train target_timestamp ({train_max.isoformat()}) "
            f">= min validation target_timestamp ({val_min.isoformat()})."
        )
    if train_max is not None and test_min is not None and train_max >= test_min:
        warnings.append(
            f"TEMPORAL_SPLIT_OVERLAP: max train target_timestamp ({train_max.isoformat()}) "
            f">= min test target_timestamp ({test_min.isoformat()})."
        )
    if val_max is not None and test_min is not None and val_max >= test_min:
        warnings.append(
            f"TEMPORAL_SPLIT_OVERLAP: max validation target_timestamp ({val_max.isoformat()}) "
            f">= min test target_timestamp ({test_min.isoformat()})."
        )

    return {
        "has_temporal_overlap": len(warnings) > 0,
        "warnings": warnings,
        "boundaries": {
            "train_max": train_max.isoformat() if train_max is not None else None,
            "validation_min": val_min.isoformat() if val_min is not None else None,
            "validation_max": val_max.isoformat() if val_max is not None else None,
            "test_min": test_min.isoformat() if test_min is not None else None,
        },
    }


def _validate_sequence_array(
    X: np.ndarray,
    *,
    name: str = "X",
    allow_empty: bool = False,
    expected_tail_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Validate 3D finite sequence tensor without mutating the input."""
    if not isinstance(X, np.ndarray):
        raise ValueError(f"{name} must be a numpy.ndarray, got {type(X).__name__}.")
    if X.ndim != 3:
        raise ValueError(f"{name} must be 3D (N, lookback, n_features), got shape {X.shape}.")
    if not allow_empty and X.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one sample for fitting.")
    if X.shape[1] < 1 or X.shape[2] < 1:
        raise ValueError(f"{name} lookback and n_features must be >= 1, got shape {X.shape}.")
    if expected_tail_shape is not None and X.shape[1:] != expected_tail_shape:
        raise ValueError(
            f"{name} shape {X.shape[1:]} does not match expected (lookback, n_features)={expected_tail_shape}."
        )
    if X.size > 0 and not np.isfinite(X).all():
        raise ValueError(f"{name} contains non-finite values (NaN or inf).")
    return X


def fit_feature_scaler(
    X_train: np.ndarray,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit global per-feature StandardScaler parameters strictly on ``X_train``.

    Zero-variance training features receive ``scale = 1.0`` (matching
    scikit-learn ``StandardScaler``) so constant metadata features remain 0.0
    after centering without division by zero.
    """
    scale_cfg = _resolve_section_config("scaling", config)
    method = str(scale_cfg.get("method", "standard")).lower()
    scope = str(scale_cfg.get("scope", "global")).lower()

    if method not in VALID_SCALING_METHODS:
        raise ValueError(
            f"Unsupported scaling method={method!r}; expected one of {VALID_SCALING_METHODS}."
        )
    if scope not in VALID_SCALING_SCOPES:
        raise ValueError(
            f"Unsupported scaling scope={scope!r}; expected one of {VALID_SCALING_SCOPES}."
        )

    arr = _validate_sequence_array(X_train, name="X_train", allow_empty=False)
    arr64 = np.asarray(arr, dtype=np.float64)
    mean = arr64.mean(axis=(0, 1))
    std = arr64.std(axis=(0, 1), ddof=0)
    scale = np.where(std == 0.0, 1.0, std)

    return {
        "method": method,
        "scope": scope,
        "lookback": int(arr.shape[1]),
        "n_features": int(arr.shape[2]),
        "n_train_samples": int(arr.shape[0]),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
    }


def transform_features(
    X: np.ndarray,
    scaler_state: dict[str, Any],
) -> np.ndarray:
    """Apply previously fitted train-only StandardScaler parameters to ``X``."""
    if not isinstance(scaler_state, dict) or "mean" not in scaler_state or "scale" not in scaler_state:
        raise ValueError("scaler_state must be a valid dictionary returned by fit_feature_scaler.")

    mean = np.asarray(scaler_state["mean"], dtype=np.float64)
    scale = np.asarray(scaler_state["scale"], dtype=np.float64)
    if mean.ndim != 1 or scale.shape != mean.shape:
        raise ValueError("Invalid scaler_state parameter shapes.")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0.0).any():
        raise ValueError("scaler_state contains non-finite or non-positive scale parameters.")

    n_features = len(mean)
    arr = _validate_sequence_array(X, name="X", allow_empty=True)
    if arr.shape[2] != n_features:
        raise ValueError(
            f"X feature dimension ({arr.shape[2]}) does not match fitted scaler ({n_features})."
        )
    if arr.shape[0] == 0:
        return np.empty(arr.shape, dtype=np.float32)

    scaled = (np.asarray(arr, dtype=np.float64) - mean[None, None, :]) / scale[None, None, :]
    return np.ascontiguousarray(scaled, dtype=np.float32)


def _validate_target_array(
    y: np.ndarray,
    *,
    name: str = "y",
    allow_empty: bool = False,
    require_non_negative: bool = True,
) -> np.ndarray:
    """Validate 1D target array; rejects non-finite and (when enabled) negative values."""
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}.")
    if not allow_empty and arr.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one target value.")
    arr64 = np.asarray(arr, dtype=np.float64)
    if arr64.size > 0 and not np.isfinite(arr64).all():
        raise ValueError(f"{name} contains non-finite values (NaN or inf).")
    if require_non_negative and arr64.size > 0 and (arr64 < 0.0).any():
        bad_min = float(arr64.min())
        raise ValueError(
            f"{name} contains negative PM2.5 values (min={bad_min}); "
            "negative targets are rejected without silent clipping."
        )
    return arr64


def fit_target_transformer(
    y_train: np.ndarray,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit PM2.5 target transformation state strictly on ``y_train``."""
    tf_cfg = _resolve_section_config("transform", config)
    pm25_target = str(tf_cfg.get("pm25_target", "log1p")).lower()
    target_scaling = str(tf_cfg.get("target_scaling", "none")).lower()
    apply_duan_smearing = bool(tf_cfg.get("apply_duan_smearing", True))

    if pm25_target not in VALID_TARGET_TRANSFORMS:
        raise ValueError(
            f"Unsupported pm25_target={pm25_target!r}; expected one of {VALID_TARGET_TRANSFORMS}."
        )
    if target_scaling not in VALID_TARGET_SCALING:
        raise ValueError(
            f"Unsupported target_scaling={target_scaling!r}; expected one of {VALID_TARGET_SCALING}."
        )

    y64 = _validate_target_array(
        y_train,
        name="y_train",
        allow_empty=False,
        require_non_negative=True,
    )

    z = np.log1p(y64) if pm25_target == "log1p" else y64.copy()

    if target_scaling == "standard":
        target_mean = float(np.mean(z))
        std = float(np.std(z, ddof=0))
        target_scale = 1.0 if std == 0.0 else std
    else:
        target_mean = 0.0
        target_scale = 1.0

    return {
        "pm25_target": pm25_target,
        "target_scaling": target_scaling,
        "apply_duan_smearing": apply_duan_smearing,
        "target_mean": target_mean,
        "target_scale": target_scale,
        "n_train_samples": int(len(y64)),
        "smearing_factor": None,
    }


def transform_target(
    y: np.ndarray,
    target_state: dict[str, Any],
) -> np.ndarray:
    """Apply fitted target transformation (e.g. ``log1p`` + optional scaling) to ``y``."""
    if not isinstance(target_state, dict) or "pm25_target" not in target_state:
        raise ValueError("target_state must be a dictionary returned by fit_target_transformer.")

    pm25_target = str(target_state["pm25_target"])
    target_scaling = str(target_state.get("target_scaling", "none"))
    if pm25_target not in VALID_TARGET_TRANSFORMS:
        raise ValueError(f"Invalid pm25_target in target_state: {pm25_target!r}.")

    y64 = _validate_target_array(
        y,
        name="y",
        allow_empty=True,
        require_non_negative=True,
    )
    if y64.size == 0:
        return np.empty((0,), dtype=np.float32)

    z = np.log1p(y64) if pm25_target == "log1p" else y64.copy()
    if target_scaling == "standard":
        mean = float(target_state["target_mean"])
        scale = float(target_state["target_scale"])
        if scale <= 0.0 or not np.isfinite(scale) or not np.isfinite(mean):
            raise ValueError("Invalid target_mean/target_scale in target_state.")
        z = (z - mean) / scale

    return np.ascontiguousarray(z, dtype=np.float32)


def compute_duan_smearing_factor(
    y_train_log: np.ndarray,
    y_train_pred_log: np.ndarray,
) -> float:
    """Compute Duan's (1983) smearing factor ``mean(exp(y_train_log - y_train_pred_log))``."""
    true_log = _validate_target_array(
        y_train_log,
        name="y_train_log",
        allow_empty=False,
        require_non_negative=False,
    )
    pred_log = _validate_target_array(
        y_train_pred_log,
        name="y_train_pred_log",
        allow_empty=False,
        require_non_negative=False,
    )
    if true_log.shape != pred_log.shape:
        raise ValueError(
            f"y_train_log shape {true_log.shape} does not match y_train_pred_log shape {pred_log.shape}."
        )

    residuals = true_log - pred_log
    with np.errstate(over="ignore"):
        exp_res = np.exp(residuals)
    if not np.isfinite(exp_res).all():
        raise ValueError("Exponential of training log residuals overflowed to non-finite values.")
    return float(np.mean(exp_res))


def set_duan_smearing_factor(
    target_state: dict[str, Any],
    y_train_log: np.ndarray,
    y_train_pred_log: np.ndarray,
) -> dict[str, Any]:
    """Return an updated copy of ``target_state`` with Duan's smearing factor recorded."""
    if not isinstance(target_state, dict) or "pm25_target" not in target_state:
        raise ValueError("target_state must be a dictionary returned by fit_target_transformer.")
    if target_state["pm25_target"] != "log1p":
        raise ValueError(
            f"Duan smearing applies only when pm25_target='log1p', got {target_state['pm25_target']!r}."
        )
    factor = compute_duan_smearing_factor(y_train_log, y_train_pred_log)
    updated = deepcopy(target_state)
    updated["smearing_factor"] = factor
    return updated


def inverse_transform_target(
    y_transformed: np.ndarray,
    target_state: dict[str, Any],
    *,
    smearing_factor: float | None = None,
) -> np.ndarray:
    """Invert target transformation back to original PM2.5 units without silent clipping."""
    if not isinstance(target_state, dict) or "pm25_target" not in target_state:
        raise ValueError("target_state must be a dictionary returned by fit_target_transformer.")

    pm25_target = str(target_state["pm25_target"])
    target_scaling = str(target_state.get("target_scaling", "none"))
    apply_smearing = bool(target_state.get("apply_duan_smearing", True))

    z = _validate_target_array(
        y_transformed,
        name="y_transformed",
        allow_empty=True,
        require_non_negative=False,
    )
    if z.size == 0:
        return np.empty((0,), dtype=np.float32)

    if target_scaling == "standard":
        mean = float(target_state["target_mean"])
        scale = float(target_state["target_scale"])
        if scale <= 0.0 or not np.isfinite(scale) or not np.isfinite(mean):
            raise ValueError("Invalid target_mean/target_scale in target_state.")
        z = z * scale + mean

    if pm25_target == "none":
        return np.ascontiguousarray(z, dtype=np.float32)

    if pm25_target != "log1p":
        raise ValueError(f"Invalid pm25_target in target_state: {pm25_target!r}.")

    effective_smearing: float | None = None
    if smearing_factor is not None:
        effective_smearing = float(smearing_factor)
    elif apply_smearing and target_state.get("smearing_factor") is not None:
        effective_smearing = float(target_state["smearing_factor"])

    if effective_smearing is not None:
        if not np.isfinite(effective_smearing) or effective_smearing <= 0.0:
            raise ValueError(
                f"smearing_factor must be positive and finite, got {effective_smearing!r}."
            )
        with np.errstate(over="ignore"):
            y_orig = effective_smearing * np.exp(z) - 1.0
    else:
        with np.errstate(over="ignore"):
            y_orig = np.expm1(z)

    if not np.isfinite(y_orig).all():
        raise ValueError("Inverse target transformation produced non-finite values.")
    return np.ascontiguousarray(y_orig, dtype=np.float32)


def validate_non_negative_seed(value: Any, *, name: str = "seed") -> int:
    """Validate a deterministic random seed is a non-negative integer (not bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")
    seed_int = int(value)
    if seed_int < 0:
        raise ValueError(f"{name} must be non-negative, got {seed_int}.")
    return seed_int


def _resolve_seed(config: dict[str, Any] | None, run_seed: int | None) -> int:
    """Resolve deterministic seed: run_seed > config models.seed > config project.seed > YAML models.seed > YAML project.seed > 42."""
    if run_seed is not None:
        return validate_non_negative_seed(run_seed, name="run_seed")

    if isinstance(config, dict):
        if "models" in config and config["models"] is not None:
            if not isinstance(config["models"], dict):
                raise ValueError(
                    f"config['models'] must be a mapping, got {type(config['models']).__name__}."
                )
            if config["models"].get("seed") is not None:
                return validate_non_negative_seed(config["models"]["seed"], name="models.seed")
        if "project" in config and config["project"] is not None:
            if not isinstance(config["project"], dict):
                raise ValueError(
                    f"config['project'] must be a mapping, got {type(config['project']).__name__}."
                )
            if config["project"].get("seed") is not None:
                return validate_non_negative_seed(config["project"]["seed"], name="project.seed")

    models_yaml = get_project_root() / "configs" / "models.yaml"
    if models_yaml.exists():
        loaded = load_yaml(models_yaml)
        yaml_seed = loaded.get("models", {}).get("seed")
        if yaml_seed is not None:
            return validate_non_negative_seed(yaml_seed, name="models.seed")

    base_yaml = get_project_root() / "configs" / "base.yaml"
    if base_yaml.exists():
        loaded_base = load_yaml(base_yaml)
        base_seed = loaded_base.get("project", {}).get("seed")
        if base_seed is not None:
            return validate_non_negative_seed(base_seed, name="project.seed")

    return validate_non_negative_seed(DEFAULT_TRAINING_CONFIG["seed"], name="default_seed")


def _resolve_model_hyperparams(
    model_name: str,
    config: dict[str, Any] | None,
) -> dict[str, Any]:
    """Merge hardcoded, YAML, and caller training hyperparameters for one model."""
    defaults_map = {
        "cnn": DEFAULT_CNN_CONFIG,
        "lstm": DEFAULT_LSTM_CONFIG,
        "lstm_am": DEFAULT_LSTM_AM_CONFIG,
    }
    merged = deepcopy(defaults_map[model_name])
    models_yaml = get_project_root() / "configs" / "models.yaml"
    if models_yaml.exists():
        loaded = load_yaml(models_yaml)
        yaml_model = loaded.get("models", {}).get(model_name)
        if isinstance(yaml_model, dict):
            merged.update(yaml_model)

    if isinstance(config, dict):
        override: Any = None
        if "models" in config and isinstance(config["models"], dict):
            override = config["models"].get(model_name)
        elif model_name in config and isinstance(config[model_name], dict):
            override = config[model_name]
        elif any(k in merged for k in config):
            override = config
        if isinstance(override, dict):
            merged.update(override)
    return merged


def _resolve_checkpoint_path(
    *,
    model_name: str,
    seed: int,
    checkpoint_path: str | Path | None,
    checkpoint_dir: str | Path | None,
    train_cfg: dict[str, Any],
    overwrite_checkpoint: bool | None,
) -> Path | None:
    """Resolve optional checkpoint file path and guard against silent overwrites."""
    if checkpoint_path is not None and checkpoint_dir is not None:
        raise ValueError("Specify at most one of 'checkpoint_path' or 'checkpoint_dir', not both.")
    if checkpoint_path is None and checkpoint_dir is None:
        return None

    if checkpoint_path is not None:
        resolved = Path(checkpoint_path)
        if resolved.exists() and resolved.is_dir():
            raise ValueError(
                f"checkpoint_path '{resolved}' is an existing directory; pass a file path or use checkpoint_dir."
            )
    else:
        template = str(
            train_cfg.get("checkpoint_filename_template", "{model_name}_seed{seed}_best.keras")
        )
        filename = template.format(model_name=model_name, seed=seed)
        resolved = Path(checkpoint_dir) / filename

    allow_overwrite = (
        bool(overwrite_checkpoint)
        if overwrite_checkpoint is not None
        else bool(train_cfg.get("overwrite_checkpoints", False))
    )
    if resolved.exists() and not allow_overwrite:
        raise FileExistsError(
            f"Checkpoint already exists at '{resolved}'. Set overwrite_checkpoint=True to replace it."
        )

    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def _unscale_to_log_space(
    y_transformed: np.ndarray,
    target_state: dict[str, Any],
) -> np.ndarray:
    """Reverse optional target standardization back to log1p space for smearing."""
    arr = np.asarray(y_transformed, dtype=np.float64)
    if str(target_state.get("target_scaling", "none")) == "standard":
        mean = float(target_state["target_mean"])
        scale = float(target_state["target_scale"])
        arr = arr * scale + mean
    return arr


class _SafeModelCheckpoint(tf.keras.callbacks.ModelCheckpoint):
    """ModelCheckpoint compatible with TF 2.14.0 ``.keras`` + ``save_best_only=True``.

    Keras 2.14.0 passes ``options=self._options`` to ``model.save`` inside the
    ``save_best_only=True`` branch, which raises ``ValueError`` for native
    ``.keras`` archives even when ``options`` is ``None``. Saves via a temporary
    file and atomic ``os.replace`` so interrupted writes cannot corrupt the
    final checkpoint.
    """

    def _save_model(self, epoch: int, batch: int | None, logs: dict[str, Any] | None) -> None:
        filepath = self._get_file_path(epoch, batch, logs)
        if self.save_best_only and not self.save_weights_only and str(filepath).endswith(".keras"):
            logs = logs or {}
            if isinstance(self.save_freq, int) or self.epochs_since_last_save >= self.period:
                self.epochs_since_last_save = 0
                current = logs.get(self.monitor)
                if current is not None:
                    current_val = float(current)
                    if np.isfinite(current_val) and self.monitor_op(current_val, self.best):
                        self.best = current_val
                        dst = Path(filepath)
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        tmp = dst.with_name(f".{dst.stem}.tmp.{os.getpid()}{dst.suffix}")
                        try:
                            self.model.save(str(tmp), overwrite=True)
                            os.replace(tmp, dst)
                        finally:
                            if tmp.exists():
                                tmp.unlink(missing_ok=True)
                        self._maybe_remove_file()
            return
        super()._save_model(epoch, batch, logs)


class _FiniteAwareEarlyStopping(tf.keras.callbacks.EarlyStopping):
    """EarlyStopping that ignores non-finite monitor values when caching/restoring best_weights."""

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        current = self.get_monitor_value(logs)
        if current is None or epoch < self.start_from_epoch:
            return
        try:
            current_is_finite = bool(np.isfinite(float(current)))
        except (TypeError, ValueError):
            current_is_finite = False

        if current_is_finite:
            super().on_epoch_end(epoch, logs=logs)
            return

        # Non-finite validation/loss epochs still advance patience, without caching invalid weights.
        self.wait += 1
        if self.wait >= self.patience and epoch > 0:
            self.stopped_epoch = epoch
            self.model.stop_training = True
            if self.restore_best_weights and self.best_weights is not None:
                self.model.set_weights(self.best_weights)


def _validate_target_ground_truth(
    metadata: pd.DataFrame,
    y: np.ndarray,
    *,
    mask: pd.DataFrame | None = None,
    raw_df: pd.DataFrame | None = None,
) -> None:
    """Verify target rows are genuinely observed and never artificially masked or imputed."""
    if "pm25_observed" not in metadata.columns:
        raise ValueError("metadata must include 'pm25_observed' column.")
    if metadata["pm25_observed"].isna().any() or not bool(metadata["pm25_observed"].astype(bool).all()):
        raise ValueError("Targets must have pm25_observed == True (cannot use originally missing rows).")

    if metadata.duplicated(subset=["sensor_id", "target_timestamp"]).any():
        raise ValueError("metadata contains duplicate (sensor_id, target_timestamp) keys.")

    if mask is not None:
        if not isinstance(mask, pd.DataFrame):
            raise ValueError(f"mask must be a DataFrame, got {type(mask).__name__}.")
        req_mask = ("sensor_id", "timestamp", "artificially_masked")
        missing_mask_cols = [c for c in req_mask if c not in mask.columns]
        if missing_mask_cols:
            raise ValueError(f"mask missing required columns: {missing_mask_cols}")
        if mask.duplicated(subset=["sensor_id", "timestamp"]).any():
            raise ValueError("mask contains duplicate (sensor_id, timestamp) keys.")
        mask_lookup = pd.Series(
            mask["artificially_masked"].to_numpy(dtype=bool, copy=False),
            index=pd.MultiIndex.from_arrays(
                [mask["sensor_id"].astype("string"), mask["timestamp"]],
                names=["sensor_id", "timestamp"],
            ),
        )
        meta_keys = pd.MultiIndex.from_arrays(
            [metadata["sensor_id"].astype("string"), metadata["target_timestamp"]],
            names=["sensor_id", "timestamp"],
        )
        matched = mask_lookup.reindex(meta_keys)
        if matched.isna().any():
            raise ValueError(
                "mask does not cover all (sensor_id, target_timestamp) rows in metadata."
            )
        if bool(matched.to_numpy(dtype=bool).any()):
            raise ValueError(
                "Artificially masked rows cannot be used as ground-truth targets."
            )

    if raw_df is not None:
        if not isinstance(raw_df, pd.DataFrame):
            raise ValueError(f"raw_df must be a DataFrame, got {type(raw_df).__name__}.")
        req_raw = ("sensor_id", "timestamp", "pm25", "pm25_observed")
        missing_raw_cols = [c for c in req_raw if c not in raw_df.columns]
        if missing_raw_cols:
            raise ValueError(f"raw_df missing required columns: {missing_raw_cols}")
        if raw_df.duplicated(subset=["sensor_id", "timestamp"]).any():
            raise ValueError("raw_df contains duplicate (sensor_id, timestamp) keys.")

        raw_indexed = raw_df.set_index(
            pd.MultiIndex.from_arrays(
                [raw_df["sensor_id"].astype("string"), raw_df["timestamp"]],
                names=["sensor_id", "timestamp"],
            )
        )
        meta_keys = pd.MultiIndex.from_arrays(
            [metadata["sensor_id"].astype("string"), metadata["target_timestamp"]],
            names=["sensor_id", "timestamp"],
        )
        matched_raw = raw_indexed.reindex(meta_keys)
        if matched_raw["pm25"].isna().any() or not bool(
            matched_raw["pm25_observed"].fillna(False).astype(bool).all()
        ):
            raise ValueError(
                "raw_df indicates missing or unobserved ground truth for one or more target rows."
            )
        raw_y = matched_raw["pm25"].to_numpy(dtype=np.float64)
        if not np.allclose(np.asarray(y, dtype=np.float64), raw_y, rtol=1e-5, atol=1e-5):
            raise ValueError(
                "Target values do not match genuine observed pm25 in raw_df; "
                "imputed values must not be used as ground truth."
            )


def predict_model(
    model: Any,
    X: np.ndarray,
    *,
    batch_size: int = 256,
) -> np.ndarray:
    """Run inference with a trained Keras model returning 1D finite ``np.float32`` predictions.

    Implements the Section 8 contract interface ``predict_model(model, X) -> np.ndarray``.
    """
    if model is None or not hasattr(model, "predict"):
        raise ValueError("model must be a trained Keras/model object exposing .predict().")

    arr = _validate_sequence_array(X, name="X", allow_empty=True)
    model_input_shape = getattr(model, "input_shape", None)
    if (
        isinstance(model_input_shape, tuple)
        and len(model_input_shape) == 3
        and model_input_shape[1] is not None
        and model_input_shape[2] is not None
    ):
        expected_tail = (int(model_input_shape[1]), int(model_input_shape[2]))
        if arr.shape[1:] != expected_tail:
            raise ValueError(
                f"X shape {arr.shape[1:]} does not match model expected input shape {expected_tail}."
            )

    if arr.shape[0] == 0:
        return np.empty((0,), dtype=np.float32)

    raw_preds = model.predict(arr, batch_size=int(batch_size), verbose=0)
    preds = np.asarray(raw_preds, dtype=np.float32)
    if preds.ndim == 2 and preds.shape[1] == 1:
        preds = preds[:, 0]
    elif preds.ndim != 1:
        raise ValueError(
            f"Expected model predictions of shape (N,) or (N, 1), got {preds.shape}."
        )
    if preds.shape[0] != arr.shape[0]:
        raise ValueError(
            f"Prediction count ({preds.shape[0]}) does not match input sample count ({arr.shape[0]})."
        )
    if not np.isfinite(preds).all():
        raise ValueError("Model produced non-finite predictions (NaN or inf).")
    return np.ascontiguousarray(preds, dtype=np.float32)


def predict_original_units(
    model: Any,
    X: np.ndarray,
    scaler_state: dict[str, Any],
    target_state: dict[str, Any],
    *,
    batch_size: int = 256,
) -> np.ndarray:
    """Scale ``X`` with train-fitted parameters, predict, and invert to original PM2.5 units."""
    X_scaled = transform_features(X, scaler_state)
    preds_transformed = predict_model(model, X_scaled, batch_size=batch_size)
    return inverse_transform_target(preds_transformed, target_state)


def train_deep_learning_model(
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    metadata: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    splits: pd.Series | None = None,
    raw_df: pd.DataFrame | None = None,
    mask: pd.DataFrame | None = None,
    checkpoint_path: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    overwrite_checkpoint: bool | None = None,
    run_seed: int | None = None,
    verbose: int = 0,
) -> dict[str, Any]:
    """Train one deep-learning model (``cnn``, ``lstm``, or ``lstm_am``) without test leakage.

    Fits feature scaling, target transformation, and Duan smearing exclusively on
    the training split, monitors validation loss for early stopping when validation
    data is present, and never exposes test rows to ``model.fit`` or selection.
    """
    normalized_name = str(model_name).lower()
    if normalized_name not in VALID_DL_MODELS:
        raise ValueError(
            f"Unsupported model_name={model_name!r}; expected one of {VALID_DL_MODELS}."
        )

    if not isinstance(metadata, pd.DataFrame):
        raise ValueError(f"metadata must be a DataFrame, got {type(metadata).__name__}.")

    arr_x = _validate_sequence_array(X, name="X", allow_empty=False)
    arr_y = _validate_target_array(
        y,
        name="y",
        allow_empty=False,
        require_non_negative=True,
    )
    if len(metadata) != arr_x.shape[0] or len(arr_y) != arr_x.shape[0]:
        raise ValueError(
            f"Mismatched lengths: X={arr_x.shape[0]}, y={len(arr_y)}, metadata={len(metadata)}."
        )

    _validate_target_ground_truth(metadata, arr_y, mask=mask, raw_df=raw_df)

    if splits is None:
        resolved_splits = assign_chronological_splits(metadata, config=config)
    else:
        if not isinstance(splits, pd.Series):
            raise ValueError(f"splits must be a pandas Series, got {type(splits).__name__}.")
        if not splits.index.equals(metadata.index):
            raise ValueError("splits index does not match metadata index.")
        if splits.isna().any() or not set(splits.astype(str).unique()).issubset(set(SPLIT_LABELS)):
            raise ValueError(f"splits contains invalid labels; expected subset of {SPLIT_LABELS}.")
        resolved_splits = splits.astype("string")

    train_mask = (resolved_splits == "train").to_numpy(dtype=bool)
    val_mask = (resolved_splits == "validation").to_numpy(dtype=bool)

    if not train_mask.any():
        raise ValueError("Training split is empty; cannot fit model or scalers.")

    train_cfg = _resolve_section_config("training", config)
    missing_val_policy = str(train_cfg.get("missing_validation_policy", "error")).lower()
    if missing_val_policy not in VALID_MISSING_VALIDATION_POLICIES:
        raise ValueError(
            f"Unsupported missing_validation_policy={missing_val_policy!r}; "
            f"expected one of {VALID_MISSING_VALIDATION_POLICIES}."
        )

    has_val = bool(val_mask.any())
    if not has_val and missing_val_policy == "error":
        raise ValueError(
            "Validation split is empty. Provide validation data or set "
            "training.missing_validation_policy='train_without_early_stopping' explicitly; "
            "test data is never substituted for validation."
        )

    # Stage 1 transformations fitted strictly on training data
    scaler_state = fit_feature_scaler(arr_x[train_mask], config=config)
    X_train_scaled = transform_features(arr_x[train_mask], scaler_state)

    target_state = fit_target_transformer(arr_y[train_mask], config=config)
    y_train_trans = transform_target(arr_y[train_mask], target_state)

    validation_data: tuple[np.ndarray, np.ndarray] | None = None
    if has_val:
        X_val_scaled = transform_features(arr_x[val_mask], scaler_state)
        y_val_trans = transform_target(arr_y[val_mask], target_state)
        validation_data = (X_val_scaled, y_val_trans)

    effective_seed = _resolve_seed(config, run_seed)
    tf.keras.utils.set_random_seed(effective_seed)

    model_hp = _resolve_model_hyperparams(normalized_name, config)
    batch_size = int(model_hp["batch_size"])
    epochs = int(model_hp["epochs"])
    patience = int(model_hp["early_stopping_patience"])
    if batch_size < 1 or epochs < 1 or patience < 1:
        raise ValueError(
            f"batch_size ({batch_size}), epochs ({epochs}), and patience ({patience}) must be >= 1."
        )

    input_shape = (int(arr_x.shape[1]), int(arr_x.shape[2]))
    builders = {
        "cnn": build_cnn,
        "lstm": build_lstm,
        "lstm_am": build_lstm_attention,
    }
    model = builders[normalized_name](input_shape, config=config)

    callbacks: list[tf.keras.callbacks.Callback] = []
    es_callback: tf.keras.callbacks.EarlyStopping | None = None
    if has_val:
        es_callback = _FiniteAwareEarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
        )
        callbacks.append(es_callback)

    ckpt_file = _resolve_checkpoint_path(
        model_name=normalized_name,
        seed=effective_seed,
        checkpoint_path=checkpoint_path,
        checkpoint_dir=checkpoint_dir,
        train_cfg=train_cfg,
        overwrite_checkpoint=overwrite_checkpoint,
    )
    if ckpt_file is not None:
        callbacks.append(
            _SafeModelCheckpoint(
                filepath=str(ckpt_file),
                monitor="val_loss" if has_val else "loss",
                save_best_only=True,
                save_weights_only=False,
            )
        )

    shuffle_train = bool(train_cfg.get("shuffle_train_batches", True))
    fit_history = model.fit(
        X_train_scaled,
        y_train_trans,
        validation_data=validation_data,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=shuffle_train,
        callbacks=callbacks,
        verbose=int(verbose),
    )

    history_dict = {
        key: [float(val) for val in values]
        for key, values in fit_history.history.items()
    }

    val_losses = history_dict.get("val_loss", [])
    best_epoch: int | None = None
    has_finite_val_loss = False
    if has_val and val_losses:
        val_arr = np.asarray(val_losses, dtype=np.float64)
        if np.isfinite(val_arr).any():
            has_finite_val_loss = True
            masked_val = np.where(np.isfinite(val_arr), val_arr, np.inf)
            best_epoch = int(np.argmin(masked_val)) + 1

    stopped_epoch: int | None = None
    early_stopping_triggered = False
    if has_val and es_callback is not None:
        raw_stopped = int(getattr(es_callback, "stopped_epoch", 0) or 0)
        stopped_epoch = raw_stopped
        early_stopping_triggered = raw_stopped > 0
        best_weights = getattr(es_callback, "best_weights", None)
        # Keras 2.14 EarlyStopping(restore_best_weights=True) restores weights only
        # when patience triggers; explicitly restore before Duan smearing / return.
        if best_weights and has_finite_val_loss:
            model.set_weights(best_weights)

    if target_state["pm25_target"] == "log1p" and bool(target_state.get("apply_duan_smearing", True)):
        y_train_pred_trans = predict_model(model, X_train_scaled, batch_size=batch_size)
        y_train_log = _unscale_to_log_space(y_train_trans, target_state)
        y_train_pred_log = _unscale_to_log_space(y_train_pred_trans, target_state)
        target_state = set_duan_smearing_factor(target_state, y_train_log, y_train_pred_log)

    saved_checkpoint_path = (
        str(ckpt_file) if (ckpt_file is not None and ckpt_file.exists()) else None
    )

    return {
        "model_name": normalized_name,
        "model": model,
        "history": history_dict,
        "scaler_state": scaler_state,
        "target_state": target_state,
        "splits": resolved_splits,
        "run_seed": effective_seed,
        "checkpoint_path": saved_checkpoint_path,
        "early_stopping_applied": has_val,
        "early_stopping_enabled": has_val,
        "early_stopping_triggered": early_stopping_triggered,
        "stopped_epoch": stopped_epoch,
        "best_epoch": best_epoch,
        "epochs_trained": len(history_dict.get("loss", [])),
        "batch_size": batch_size,
        "max_epochs": epochs,
        "early_stopping_patience": patience,
    }


def format_predictions(
    metadata: pd.DataFrame,
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    *,
    model_name: str,
    imputation: str,
    availability: float,
    run_seed: int,
    split: pd.Series | Sequence[str] | str,
    raw_df: pd.DataFrame | None = None,
    mask: pd.DataFrame | None = None,
    scale: str = "original",
) -> pd.DataFrame:
    """Format model predictions into the canonical 11-column Section 8.1 schema.

    Preserves ``metadata`` row order, validates lengths and ``(sensor_id,
    target_timestamp)`` uniqueness, enforces original PM2.5 scale, and blocks
    imputed or artificially masked rows from serving as ground-truth targets.
    """
    if not isinstance(metadata, pd.DataFrame):
        raise ValueError(f"metadata must be a DataFrame, got {type(metadata).__name__}.")

    req_meta = ("timestamp", "target_timestamp", "sensor_id", "pm25_observed")
    missing_meta = [c for c in req_meta if c not in metadata.columns]
    if missing_meta:
        raise ValueError(f"metadata is missing required columns: {missing_meta}")

    if (
        metadata["timestamp"].isna().any()
        or metadata["target_timestamp"].isna().any()
        or metadata["sensor_id"].isna().any()
    ):
        raise ValueError("metadata timestamp, target_timestamp, and sensor_id must not contain nulls.")

    if str(scale).lower() != "original":
        raise ValueError(
            f"Canonical predictions require scale='original' PM2.5 units, got {scale!r}."
        )

    model_str = str(model_name).strip().lower()
    if not model_str:
        raise ValueError("model_name must be a non-empty string.")

    imp_str = str(imputation).strip().lower()
    if imp_str not in VALID_IMPUTATION_LABELS:
        raise ValueError(
            f"Unsupported imputation={imputation!r}; expected one of {VALID_IMPUTATION_LABELS}."
        )

    if isinstance(availability, bool) or not isinstance(availability, (int, float)) or not (0.0 < float(availability) <= 1.0):
        raise ValueError(f"availability must be in (0.0, 1.0], got {availability!r}.")
    avail_f = float(availability)

    if isinstance(run_seed, bool) or not isinstance(run_seed, (int, np.integer)):
        raise ValueError(f"run_seed must be an integer, got {run_seed!r}.")
    seed_i = int(run_seed)

    n = len(metadata)
    y_true_arr = _validate_target_array(
        np.asarray(y_true),
        name="y_true",
        allow_empty=True,
        require_non_negative=True,
    )
    y_pred_arr = _validate_target_array(
        np.asarray(y_pred),
        name="y_pred",
        allow_empty=True,
        require_non_negative=False,
    )
    if len(y_true_arr) != n or len(y_pred_arr) != n:
        raise ValueError(
            f"Length mismatch: metadata={n}, y_true={len(y_true_arr)}, y_pred={len(y_pred_arr)}."
        )

    if n > 0:
        _validate_target_ground_truth(metadata, y_true_arr, mask=mask, raw_df=raw_df)

    if isinstance(split, str):
        split_values = [split] * n
    elif isinstance(split, pd.Series):
        if not split.index.equals(metadata.index):
            raise ValueError("split Series index does not match metadata index.")
        split_values = split.astype(str).tolist()
    elif isinstance(split, Sequence):
        if len(split) != n:
            raise ValueError(f"split sequence length ({len(split)}) does not match metadata ({n}).")
        split_values = [str(s) for s in split]
    else:
        raise ValueError(f"Unsupported split type: {type(split).__name__}.")

    invalid_splits = sorted(set(split_values) - set(SPLIT_LABELS))
    if invalid_splits:
        raise ValueError(
            f"Invalid split labels {invalid_splits}; expected subset of {SPLIT_LABELS}."
        )

    out = pd.DataFrame(
        {
            "timestamp": metadata["timestamp"].reset_index(drop=True),
            "target_timestamp": metadata["target_timestamp"].reset_index(drop=True),
            "sensor_id": metadata["sensor_id"].astype("string").reset_index(drop=True),
            "y_true": pd.Series(np.asarray(y_true_arr, dtype=np.float32), dtype="float32"),
            "y_pred": pd.Series(np.asarray(y_pred_arr, dtype=np.float32), dtype="float32"),
            "model": pd.Series([model_str] * n, dtype="string"),
            "imputation": pd.Series([imp_str] * n, dtype="string"),
            "availability": pd.Series(np.full(n, avail_f, dtype=np.float64), dtype="float64"),
            "run_seed": pd.Series(np.full(n, seed_i, dtype=np.int64), dtype="int64"),
            "split": pd.Series(split_values, dtype="string"),
            "scale": pd.Series(["original"] * n, dtype="string"),
        }
    )
    return out[list(PREDICTION_COLUMNS)]


def align_predictions_by_key(
    reference_df: pd.DataFrame,
    candidate_df: pd.DataFrame,
    *,
    how: str = "inner",
) -> pd.DataFrame:
    """Align two prediction DataFrames strictly by ``(sensor_id, target_timestamp)``."""
    for label, df in (("reference_df", reference_df), ("candidate_df", candidate_df)):
        for col in ("sensor_id", "target_timestamp", "y_true", "y_pred"):
            if col not in df.columns:
                raise ValueError(f"{label} missing required column '{col}'.")
        if df.duplicated(subset=["sensor_id", "target_timestamp"]).any():
            raise ValueError(f"{label} contains duplicate (sensor_id, target_timestamp) keys.")

    if how not in ("inner", "left"):
        raise ValueError(f"Unsupported alignment mode how={how!r}; expected 'inner' or 'left'.")

    merged = reference_df.merge(
        candidate_df,
        on=["sensor_id", "target_timestamp"],
        how=how,
        suffixes=("_ref", "_cand"),
        sort=False,
    )
    if merged["y_true_ref"].notna().all() and merged["y_true_cand"].notna().all():
        if not np.allclose(
            merged["y_true_ref"].to_numpy(dtype=np.float64),
            merged["y_true_cand"].to_numpy(dtype=np.float64),
            rtol=1e-5,
            atol=1e-5,
        ):
            raise ValueError(
                "Aligned prediction tables disagree on ground-truth y_true for matching keys."
            )
    return merged
