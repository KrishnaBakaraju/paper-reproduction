"""Member 4 deep-learning experiment runner and manifest/leakage auditing.

Coordinates the Member 4 experiment matrix across availability levels,
imputation methods, DL models (``cnn``, ``lstm``, ``lstm_am``), and seeds
using existing Member 1/2/4 interfaces without modifying Member 1/2 code.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import platform
import time
from typing import Any
import warnings

import numpy as np
import pandas as pd
import tensorflow as tf

from src.common.config import ConfigError, get_project_root, load_config, load_yaml, validate_data_config
from src.missingness.imputation import VALID_IMPUTATION_METHODS, impute_pm25_with_diagnostics
from src.missingness.masks import apply_missing_mask, generate_missing_mask, summarize_mask
from src.models.data_adapter import load_canonical_or_wide_dataset, resolve_adapter_config
from src.models.sequences import VALID_MET_NAN_POLICIES, build_sequences, summarize_sequence_retention
from src.models.training import (
    PREDICTION_COLUMNS,
    SPLIT_LABELS,
    VALID_DL_MODELS,
    VALID_MISSING_VALIDATION_POLICIES,
    VALID_SCALING_METHODS,
    VALID_SCALING_SCOPES,
    VALID_SPLIT_BOUNDARY_MODES,
    VALID_SPLIT_STRATEGIES,
    VALID_TARGET_SCALING,
    VALID_TARGET_TRANSFORMS,
    _resolve_model_hyperparams,
    _resolve_section_config,
    assign_chronological_splits,
    audit_split_temporal_separation,
    format_predictions,
    predict_original_units,
    train_deep_learning_model,
    validate_non_negative_seed,
)


VALID_KRIGING_VARIOGRAM_MODES: tuple[str, ...] = (
    "config_default",
    "per_timestamp_ols",
)


def _deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two mappings without mutating inputs."""
    merged = deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge_dicts(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _validate_positive_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ConfigError(f"{name} must be a positive integer, got {value!r}.")
    val = int(value)
    if val < 1:
        raise ConfigError(f"{name} must be >= 1, got {val}.")
    return val


def _validate_seed_or_config_error(value: Any, *, name: str) -> int:
    try:
        return validate_non_negative_seed(value, name=name)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc


def validate_models_config(config: dict[str, Any]) -> None:
    """Validate Member 4 configuration sections and seed settings immediately on load."""
    if not isinstance(config, dict):
        raise ConfigError(f"Merged configuration must be a mapping, got {type(config).__name__}.")

    if "project" in config and config["project"] is not None:
        if not isinstance(config["project"], dict):
            raise ConfigError("project configuration must be a mapping.")
        if config["project"].get("seed") is not None:
            _validate_seed_or_config_error(config["project"]["seed"], name="project.seed")

    if "missingness" in config and config["missingness"] is not None:
        if not isinstance(config["missingness"], dict):
            raise ConfigError("missingness configuration must be a mapping.")
        if config["missingness"].get("seed") is not None:
            _validate_seed_or_config_error(config["missingness"]["seed"], name="missingness.seed")

    models_cfg = config.get("models")
    if not isinstance(models_cfg, dict):
        raise ConfigError("Configuration must define a 'models' mapping.")

    if models_cfg.get("seed") is not None:
        _validate_seed_or_config_error(models_cfg["seed"], name="models.seed")

    # Sequence settings
    if "sequence" in models_cfg and models_cfg["sequence"] is not None:
        seq_cfg = models_cfg["sequence"]
        if not isinstance(seq_cfg, dict):
            raise ConfigError("models.sequence must be a mapping.")
        if "lookback_hours" in seq_cfg:
            _validate_positive_int(seq_cfg["lookback_hours"], name="models.sequence.lookback_hours")
        if "horizon_hours" in seq_cfg:
            _validate_positive_int(seq_cfg["horizon_hours"], name="models.sequence.horizon_hours")
        if "features" in seq_cfg:
            feats = seq_cfg["features"]
            if (
                not isinstance(feats, (list, tuple))
                or not feats
                or any(not isinstance(f, str) or not f.strip() for f in feats)
            ):
                raise ConfigError("models.sequence.features must be a non-empty list of strings.")
        if "met_nan_policy" in seq_cfg and str(seq_cfg["met_nan_policy"]) not in VALID_MET_NAN_POLICIES:
            raise ConfigError(
                f"Invalid models.sequence.met_nan_policy={seq_cfg['met_nan_policy']!r}; "
                f"expected one of {VALID_MET_NAN_POLICIES}."
            )

    # Split settings
    if "split" in models_cfg and models_cfg["split"] is not None:
        split_cfg = models_cfg["split"]
        if not isinstance(split_cfg, dict):
            raise ConfigError("models.split must be a mapping.")
        if "strategy" in split_cfg and str(split_cfg["strategy"]) not in VALID_SPLIT_STRATEGIES:
            raise ConfigError(f"Invalid models.split.strategy={split_cfg['strategy']!r}.")
        if "boundary_mode" in split_cfg and str(split_cfg["boundary_mode"]) not in VALID_SPLIT_BOUNDARY_MODES:
            raise ConfigError(
                f"Invalid models.split.boundary_mode={split_cfg['boundary_mode']!r}; "
                f"expected one of {VALID_SPLIT_BOUNDARY_MODES}."
            )
        if any(k in split_cfg for k in ("train_fraction", "val_fraction", "test_fraction")):
            tr_raw = split_cfg.get("train_fraction", 0.72)
            va_raw = split_cfg.get("val_fraction", 0.08)
            te_raw = split_cfg.get("test_fraction", 0.20)
            for name, raw in (("train_fraction", tr_raw), ("val_fraction", va_raw), ("test_fraction", te_raw)):
                if isinstance(raw, bool) or not isinstance(raw, (int, float, np.integer, np.floating)):
                    raise ConfigError(f"models.split.{name} must be a float, got {raw!r}.")
            tr, va, te = float(tr_raw), float(va_raw), float(te_raw)
            if not all(np.isfinite(x) for x in (tr, va, te)):
                raise ConfigError("models.split fractions must be finite.")
            if not (0.0 < tr < 1.0) or not (0.0 <= va < 1.0) or not (0.0 < te < 1.0):
                raise ConfigError(
                    f"models.split fractions must satisfy 0<train<1, 0<=val<1, 0<test<1; got {(tr, va, te)}."
                )
            if abs((tr + va + te) - 1.0) > 1e-6:
                raise ConfigError(
                    f"models.split fractions must sum to 1.0, got {tr + va + te:.6f}."
                )

    # Scaling & transform settings
    if "scaling" in models_cfg and models_cfg["scaling"] is not None:
        sc_cfg = models_cfg["scaling"]
        if not isinstance(sc_cfg, dict):
            raise ConfigError("models.scaling must be a mapping.")
        if "method" in sc_cfg and str(sc_cfg["method"]) not in VALID_SCALING_METHODS:
            raise ConfigError(f"Invalid models.scaling.method={sc_cfg['method']!r}.")
        if "scope" in sc_cfg and str(sc_cfg["scope"]) not in VALID_SCALING_SCOPES:
            raise ConfigError(f"Invalid models.scaling.scope={sc_cfg['scope']!r}.")

    if "transform" in models_cfg and models_cfg["transform"] is not None:
        tr_cfg = models_cfg["transform"]
        if not isinstance(tr_cfg, dict):
            raise ConfigError("models.transform must be a mapping.")
        if "pm25_target" in tr_cfg and str(tr_cfg["pm25_target"]) not in VALID_TARGET_TRANSFORMS:
            raise ConfigError(f"Invalid models.transform.pm25_target={tr_cfg['pm25_target']!r}.")
        if "target_scaling" in tr_cfg and str(tr_cfg["target_scaling"]) not in VALID_TARGET_SCALING:
            raise ConfigError(f"Invalid models.transform.target_scaling={tr_cfg['target_scaling']!r}.")
        if "apply_duan_smearing" in tr_cfg and not isinstance(tr_cfg["apply_duan_smearing"], bool):
            raise ConfigError("models.transform.apply_duan_smearing must be a boolean.")

    # Training settings
    if "training" in models_cfg and models_cfg["training"] is not None:
        trn_cfg = models_cfg["training"]
        if not isinstance(trn_cfg, dict):
            raise ConfigError("models.training must be a mapping.")
        if (
            "missing_validation_policy" in trn_cfg
            and str(trn_cfg["missing_validation_policy"]) not in VALID_MISSING_VALIDATION_POLICIES
        ):
            raise ConfigError(
                f"Invalid models.training.missing_validation_policy={trn_cfg['missing_validation_policy']!r}."
            )
        for b_key in ("shuffle_train_batches", "overwrite_checkpoints"):
            if b_key in trn_cfg and not isinstance(trn_cfg[b_key], bool):
                raise ConfigError(f"models.training.{b_key} must be a boolean.")

    # Data adapter rules
    if "data_adapter" in models_cfg and models_cfg["data_adapter"] is not None:
        if not isinstance(models_cfg["data_adapter"], dict):
            raise ConfigError("models.data_adapter must be a mapping.")
        try:
            resolve_adapter_config(config)
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc

    # Model hyperparameters
    for m_name in VALID_DL_MODELS:
        if m_name in models_cfg and models_cfg[m_name] is not None:
            hp = models_cfg[m_name]
            if not isinstance(hp, dict):
                raise ConfigError(f"models.{m_name} must be a mapping.")
            for int_key in ("epochs", "batch_size", "early_stopping_patience"):
                if int_key in hp:
                    _validate_positive_int(hp[int_key], name=f"models.{m_name}.{int_key}")

    # Experiment matrix selectors & seeds
    if "experiment" in models_cfg and models_cfg["experiment"] is not None:
        exp_cfg = models_cfg["experiment"]
        if not isinstance(exp_cfg, dict):
            raise ConfigError("models.experiment must be a mapping.")
        if exp_cfg.get("mask_seed") is not None:
            _validate_seed_or_config_error(exp_cfg["mask_seed"], name="models.experiment.mask_seed")
        if exp_cfg.get("run_seeds") is not None:
            raw_runs = exp_cfg["run_seeds"]
            if not isinstance(raw_runs, (list, tuple)) or not raw_runs:
                raise ConfigError("models.experiment.run_seeds must be a non-empty list of integers.")
            parsed_runs = [
                _validate_seed_or_config_error(s, name="models.experiment.run_seeds")
                for s in raw_runs
            ]
            if len(set(parsed_runs)) != len(parsed_runs):
                raise ConfigError(f"Duplicate random seeds in models.experiment.run_seeds={parsed_runs!r}.")
        if "availabilities" in exp_cfg and exp_cfg["availabilities"] is not None:
            raw_av = exp_cfg["availabilities"]
            if not isinstance(raw_av, (list, tuple)) or not raw_av:
                raise ConfigError("models.experiment.availabilities cannot be empty.")
            try:
                _validate_matrix_selectors(
                    avail_list=[float(a) for a in raw_av],
                    imp_list=list(VALID_IMPUTATION_METHODS),
                    model_list=list(VALID_DL_MODELS),
                    seed_list=[0],
                )
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"Invalid models.experiment.availabilities: {exc}") from exc
        if "imputations" in exp_cfg and exp_cfg["imputations"] is not None:
            raw_im = exp_cfg["imputations"]
            if not isinstance(raw_im, (list, tuple)) or not raw_im:
                raise ConfigError("models.experiment.imputations cannot be empty.")
            try:
                _validate_matrix_selectors(
                    avail_list=[0.9],
                    imp_list=[str(m).lower() for m in raw_im],
                    model_list=list(VALID_DL_MODELS),
                    seed_list=[0],
                )
            except ValueError as exc:
                raise ConfigError(f"Invalid models.experiment.imputations: {exc}") from exc
        if "dl_models" in exp_cfg and exp_cfg["dl_models"] is not None:
            raw_md = exp_cfg["dl_models"]
            if not isinstance(raw_md, (list, tuple)) or not raw_md:
                raise ConfigError("models.experiment.dl_models cannot be empty.")
            try:
                _validate_matrix_selectors(
                    avail_list=[0.9],
                    imp_list=list(VALID_IMPUTATION_METHODS),
                    model_list=[str(m).lower() for m in raw_md],
                    seed_list=[0],
                )
            except ValueError as exc:
                raise ConfigError(f"Invalid models.experiment.dl_models: {exc}") from exc
        if "save_splits" in exp_cfg and exp_cfg["save_splits"] is not None:
            ss = exp_cfg["save_splits"]
            if not isinstance(ss, (list, tuple)) or not ss or not set(str(x) for x in ss).issubset(set(SPLIT_LABELS)):
                raise ConfigError(f"Invalid models.experiment.save_splits={ss!r}; expected subset of {SPLIT_LABELS}.")
        if "kriging_variogram_mode" in exp_cfg and exp_cfg["kriging_variogram_mode"] is not None:
            if str(exp_cfg["kriging_variogram_mode"]) not in VALID_KRIGING_VARIOGRAM_MODES:
                raise ConfigError(
                    f"Invalid models.experiment.kriging_variogram_mode={exp_cfg['kriging_variogram_mode']!r}."
                )
        if "save_checkpoints" in exp_cfg and exp_cfg["save_checkpoints"] is not None:
            if not isinstance(exp_cfg["save_checkpoints"], bool):
                raise ConfigError("models.experiment.save_checkpoints must be a boolean.")
        if "require_full_sensor_coverage" in exp_cfg and exp_cfg["require_full_sensor_coverage"] is not None:
            if not isinstance(exp_cfg["require_full_sensor_coverage"], bool):
                raise ConfigError("models.experiment.require_full_sensor_coverage must be a boolean.")


def resolve_mask_seed(
    config: dict[str, Any],
    explicit_mask_seed: int | None = None,
) -> tuple[int, str]:
    """Resolve effective mask seed and source: arg > experiment > missingness > project > 42."""
    if explicit_mask_seed is not None:
        return validate_non_negative_seed(explicit_mask_seed, name="mask_seed"), "explicit_argument"

    exp_mask = config.get("models", {}).get("experiment", {}).get("mask_seed")
    if exp_mask is not None:
        return validate_non_negative_seed(exp_mask, name="models.experiment.mask_seed"), "models.experiment.mask_seed"

    miss_seed = config.get("missingness", {}).get("seed")
    if miss_seed is not None:
        return validate_non_negative_seed(miss_seed, name="missingness.seed"), "missingness.seed"

    proj_seed = config.get("project", {}).get("seed")
    if proj_seed is not None:
        return validate_non_negative_seed(proj_seed, name="project.seed"), "project.seed"

    return 42, "default"


def resolve_run_seeds(
    config: dict[str, Any],
    explicit_run_seeds: list[int] | tuple[int, ...] | None = None,
) -> tuple[list[int], str]:
    """Resolve effective training seeds and source: arg > experiment > models > project > 42."""
    if explicit_run_seeds is not None:
        if not isinstance(explicit_run_seeds, (list, tuple)) or not explicit_run_seeds:
            raise ValueError("run_seeds cannot be empty.")
        seeds = [validate_non_negative_seed(s, name="run_seeds") for s in explicit_run_seeds]
        return seeds, "explicit_argument"

    exp_runs = config.get("models", {}).get("experiment", {}).get("run_seeds")
    if exp_runs is not None:
        if not isinstance(exp_runs, (list, tuple)) or not exp_runs:
            raise ValueError("models.experiment.run_seeds cannot be empty.")
        seeds = [validate_non_negative_seed(s, name="models.experiment.run_seeds") for s in exp_runs]
        return seeds, "models.experiment.run_seeds"

    mod_seed = config.get("models", {}).get("seed")
    if mod_seed is not None:
        return [validate_non_negative_seed(mod_seed, name="models.seed")], "models.seed"

    proj_seed = config.get("project", {}).get("seed")
    if proj_seed is not None:
        return [validate_non_negative_seed(proj_seed, name="project.seed")], "project.seed"

    return [42], "default"


def load_experiment_config(
    *,
    models_config_path: str | Path | None = None,
    data_config_path: str | Path | None = None,
    base_config_path: str | Path | None = None,
    missingness_config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load, merge, and validate base, data, missingness, models, and override configs."""
    root = get_project_root()
    merged = load_config(
        data_config_path=data_config_path,
        base_config_path=base_config_path,
        missingness_config_path=missingness_config_path,
    )
    resolved_models = (
        Path(models_config_path)
        if models_config_path is not None
        else root / "configs" / "models.yaml"
    )
    if resolved_models.exists():
        models_cfg = load_yaml(resolved_models)
        merged = _deep_merge_dicts(merged, models_cfg)
    if overrides is not None:
        if not isinstance(overrides, dict):
            raise ConfigError(f"overrides must be a mapping, got {type(overrides).__name__}.")
        merged = _deep_merge_dicts(merged, overrides)

    # Validate the FINAL merged configuration after all YAML files and overrides.
    validate_data_config(merged)
    validate_models_config(merged)
    return merged


def audit_imputation_leakage(
    method: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Inspect effective imputation and sequence settings for temporal leakage risks.

    Verified directly against ``src/missingness/{mean,knn,kriging}.py`` and
    ``src/models/sequences.py``:
    - ``none``: row deletion / pass-through has no cross-timestamp fitting.
    - ``knn``: per-timestamp spatial Haversine neighbors only (no future leak).
    - ``mean``: ``grouping_key='timestamp'`` is strictly concurrent;
      ``'hour_of_day'`` and ``'sensor_hour_of_day'`` pool across future days.
    - ``kriging``: requires ``temporal_handling='per_timestamp'``.
      ``variogram_fitting='pooled_empirical_ols'`` (default in
      ``configs/missingness.yaml``) fits one global empirical variogram across all
      timestamps in the passed DataFrame, leaking test-period semivariances into
      training imputation. ``'per_timestamp_ols'`` avoids cross-timestamp
      leakage whenever ``min_observations >= 3``.
    - ``met_nan_policy``: both ``'drop'`` and ``'ffill'`` are strictly causal.
    """
    imp_cfg = config.get("missingness", {}).get("imputation", {})
    seq_cfg = config.get("models", {}).get("sequence", {})
    if not seq_cfg and "sequence" in config:
        seq_cfg = config["sequence"]
    met_nan_policy = str(seq_cfg.get("met_nan_policy", "drop"))

    risks: list[str] = []
    strict_leakage_free = True
    effective_params: dict[str, Any]

    if met_nan_policy not in VALID_MET_NAN_POLICIES:
        strict_leakage_free = False
        risks.append(
            f"UNRESOLVED_LEAKAGE_RISK: unrecognized sequence met_nan_policy={met_nan_policy!r}; "
            f"expected one of {VALID_MET_NAN_POLICIES}."
        )

    if method == "none":
        none_cfg = dict(imp_cfg.get("none", {}))
        effective_params = {
            "deletion_policy": str(none_cfg.get("deletion_policy", "drop_missing_pm25_rows")),
        }
    elif method == "mean":
        mean_cfg = dict(imp_cfg.get("mean", {}))
        grouping_key = str(mean_cfg.get("grouping_key", "timestamp"))
        min_frac = float(mean_cfg.get("min_sensor_fraction", 0.5))
        effective_params = {
            "grouping_key": grouping_key,
            "min_sensor_fraction": min_frac,
        }
        if grouping_key != "timestamp":
            strict_leakage_free = False
            risks.append(
                f"UNRESOLVED_LEAKAGE_RISK: mean imputation with grouping_key={grouping_key!r} "
                "pools PM2.5 across future timestamps (including test period)."
            )
    elif method == "knn":
        knn_cfg = dict(imp_cfg.get("knn", {}))
        effective_params = {
            "k": int(knn_cfg.get("k", 3)),
            "weighting": str(knn_cfg.get("weighting", "inverse_distance")),
            "power": float(knn_cfg.get("power", 1.0)),
            "min_neighbors": int(knn_cfg.get("min_neighbors", 1)),
            "zero_distance_policy": str(knn_cfg.get("zero_distance_policy", "exact_mean")),
        }
    elif method == "kriging":
        krig_cfg = dict(imp_cfg.get("kriging", {}))
        variogram_fitting = str(krig_cfg.get("variogram_fitting", "pooled_empirical_ols"))
        temporal_handling = str(krig_cfg.get("temporal_handling", "per_timestamp"))
        min_obs = int(krig_cfg.get("min_observations", 3))
        effective_params = {
            "variogram_model": str(krig_cfg.get("variogram_model", "spherical")),
            "variogram_fitting": variogram_fitting,
            "projection": str(krig_cfg.get("projection", "local_tangent_km")),
            "temporal_handling": temporal_handling,
            "min_observations": min_obs,
        }
        if temporal_handling != "per_timestamp":
            strict_leakage_free = False
            risks.append(
                f"UNRESOLVED_LEAKAGE_RISK: kriging temporal_handling={temporal_handling!r} "
                "is unsupported for leakage-free guarantees; expected 'per_timestamp'."
            )
        if variogram_fitting == "pooled_empirical_ols":
            strict_leakage_free = False
            risks.append(
                "UNRESOLVED_LEAKAGE_RISK: kriging variogram_fitting='pooled_empirical_ols' "
                "fits one global variogram across all timestamps in the DataFrame "
                "(including test timestamps); existing Member 2 interface does not accept "
                "pre-fitted train-only variogram parameters."
            )
        elif variogram_fitting == "per_timestamp_ols" and min_obs < 3:
            strict_leakage_free = False
            risks.append(
                "UNRESOLVED_LEAKAGE_RISK: kriging with variogram_fitting='per_timestamp_ols' "
                f"and min_observations={min_obs} (< 3) falls back to global pooled_params "
                "when fewer than 3 sensors are observed."
            )
        elif variogram_fitting not in ("pooled_empirical_ols", "per_timestamp_ols"):
            strict_leakage_free = False
            risks.append(
                f"UNRESOLVED_LEAKAGE_RISK: unrecognized kriging variogram_fitting={variogram_fitting!r}."
            )
    else:
        raise ValueError(
            f"Unsupported imputation method={method!r}; expected one of {VALID_IMPUTATION_METHODS}."
        )

    return {
        "method": method,
        "met_nan_policy": met_nan_policy,
        "strict_leakage_free": strict_leakage_free,
        "unresolved_risks": risks,
        "effective_imputation_params": effective_params,
    }


def _apply_kriging_variogram_mode(
    config: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    """Return a copy of config with runner-selected Kriging variogram mode applied."""
    if mode not in VALID_KRIGING_VARIOGRAM_MODES:
        raise ValueError(
            f"Unsupported kriging_variogram_mode={mode!r}; "
            f"expected one of {VALID_KRIGING_VARIOGRAM_MODES}."
        )
    updated = deepcopy(config)
    if mode == "per_timestamp_ols":
        updated.setdefault("missingness", {}).setdefault("imputation", {}).setdefault(
            "kriging", {}
        )["variogram_fitting"] = "per_timestamp_ols"
    return updated


def _infer_is_synthetic(
    dataset_path: str | Path,
    raw_df: pd.DataFrame,
    config: dict[str, Any],
    explicit_flag: bool | None,
) -> bool:
    """Detect whether the input dataset is synthetic software-testing data."""
    if explicit_flag is True:
        return True
    syn_cfg_path = config.get("data", {}).get("synthetic", {}).get("output_path")
    resolved = Path(dataset_path).resolve()
    if syn_cfg_path:
        syn_resolved = (get_project_root() / str(syn_cfg_path)).resolve()
        if resolved == syn_resolved:
            return True
    if "synthetic" in resolved.parts or resolved.name.startswith("synthetic_"):
        return True
    if not raw_df.empty and raw_df["sensor_id"].astype(str).str.startswith("PA_SYN_").all():
        return True
    return bool(explicit_flag) if explicit_flag is not None else False


def build_eligible_target_timestamps(
    raw_df: pd.DataFrame,
    *,
    lookback: int,
    horizon: int,
    frequency: str = "1h",
) -> pd.DatetimeIndex:
    """Build the continuous elapsed-time reference spine of eligible target timestamps.

    The earliest eligible target instant is ``study_start + (lookback + horizon - 1) * step``
    using true elapsed time (not present-row slicing), and the returned grid spans
    continuously to ``study_end`` at ``frequency`` so missing timestamps never
    shorten warm-up or compress global split boundaries.
    """
    if raw_df.empty:
        return pd.DatetimeIndex([], dtype=raw_df["timestamp"].dtype)

    step = pd.Timedelta(frequency)
    if step <= pd.Timedelta(0):
        raise ValueError(f"Sequence frequency must be positive, got {frequency!r}.")

    sorted_raw_ts = pd.DatetimeIndex(raw_df["timestamp"]).unique().sort_values()
    study_start = sorted_raw_ts[0]
    study_end = sorted_raw_ts[-1]
    if ((sorted_raw_ts - study_start) % step != pd.Timedelta(0)).any():
        raise ValueError(
            f"Dataset timestamps are not aligned to configured frequency {frequency!r}."
        )

    warmup_steps = int(lookback) + int(horizon) - 1
    first_eligible_ts = study_start + warmup_steps * step
    if first_eligible_ts > study_end:
        return pd.DatetimeIndex([], dtype=raw_df["timestamp"].dtype)
    return pd.date_range(start=first_eligible_ts, end=study_end, freq=step)


def _format_availability_tag(availability: float) -> str:
    """Losslessly format availability float for directory names without rounding collisions."""
    return format(float(availability), ".15g")


def _cell_output_dir(
    output_dir: Path,
    *,
    availability: float,
    mask_seed: int,
    imputation: str,
    model_name: str,
    run_seed: int,
) -> Path:
    """Build deterministic per-cell artifact directory path including mask_seed."""
    avail_tag = _format_availability_tag(availability)
    return (
        output_dir
        / f"avail_{avail_tag}"
        / f"mask_{int(mask_seed)}"
        / f"imp_{imputation}"
        / f"model_{model_name}"
        / f"seed_{int(run_seed)}"
    )


def _format_cell_id(
    *,
    availability: float,
    mask_seed: int,
    imputation: str,
    model_name: str,
    run_seed: int,
) -> str:
    avail_tag = _format_availability_tag(availability)
    return (
        f"avail={avail_tag}|mask_seed={int(mask_seed)}|"
        f"imp={imputation}|model={model_name}|seed={int(run_seed)}"
    )


def _software_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }


def _build_split_counts(splits: pd.Series) -> dict[str, int]:
    return {label: int((splits == label).sum()) for label in SPLIT_LABELS}


def compute_per_sensor_split_diagnostics(
    *,
    raw_df: pd.DataFrame,
    imputed_df: pd.DataFrame,
    metadata: pd.DataFrame,
    splits: pd.Series,
    mask: pd.DataFrame | None = None,
    lookback: int = 24,
    horizon: int = 1,
    config: dict[str, Any] | None = None,
    reference_timestamps: pd.DatetimeIndex | None = None,
    split_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine per-sensor retention attribution with actual ``splits`` assignments."""
    if len(metadata) != len(splits):
        raise ValueError("metadata and splits must have equal length.")

    retention_by_sensor = summarize_sequence_retention(
        raw_df,
        imputed_df,
        lookback=lookback,
        horizon=horizon,
        config=config,
        mask=mask,
    )

    split_cfg = _resolve_section_config("split", config)
    boundary_mode = str(split_cfg.get("boundary_mode", "global_timestamp")).lower()

    # Derive calendar split boundaries via assign_chronological_splits without recreating split logic
    global_t_train_end: pd.Timestamp | None = None
    global_t_val_end: pd.Timestamp | None = None
    if boundary_mode == "global_timestamp" and reference_timestamps is not None and len(reference_timestamps) > 0:
        ref_df = pd.DataFrame(
            {
                "sensor_id": pd.Series(["__ref__"] * len(reference_timestamps), dtype="string"),
                "target_timestamp": pd.Series(reference_timestamps),
            }
        )
        ref_splits = assign_chronological_splits(
            ref_df,
            config=config,
            reference_timestamps=reference_timestamps,
        )
        ref_ts_series = ref_df["target_timestamp"]
        if isinstance(ref_ts_series.dtype, pd.DatetimeTZDtype):
            ref_ts_cmp = ref_ts_series.dt.tz_convert("UTC")
        else:
            ref_ts_cmp = ref_ts_series
        if (ref_splits == "train").any():
            global_t_train_end = ref_ts_cmp.loc[ref_splits == "train"].max()
        if (ref_splits == "validation").any():
            global_t_val_end = ref_ts_cmp.loc[ref_splits == "validation"].max()
    elif split_audit is not None and isinstance(split_audit.get("boundaries"), dict) and boundary_mode == "global_timestamp":
        b = split_audit["boundaries"]
        if b.get("train_max") is not None:
            global_t_train_end = pd.Timestamp(b["train_max"])
            if global_t_train_end.tzinfo is not None:
                global_t_train_end = global_t_train_end.tz_convert("UTC")
        if b.get("validation_max") is not None:
            global_t_val_end = pd.Timestamp(b["validation_max"])
            if global_t_val_end.tzinfo is not None:
                global_t_val_end = global_t_val_end.tz_convert("UTC")

    raw_sids = raw_df["sensor_id"].astype("string") if not raw_df.empty else pd.Series([], dtype="string")
    raw_ts_all = raw_df["timestamp"] if not raw_df.empty else pd.Series([], dtype="datetime64[ns, UTC]")
    raw_ts_cmp = raw_ts_all.dt.tz_convert("UTC") if isinstance(raw_ts_all.dtype, pd.DatetimeTZDtype) else raw_ts_all
    meta_sids = metadata["sensor_id"].astype("string") if not metadata.empty else pd.Series([], dtype="string")
    meta_ts_all = metadata["target_timestamp"] if not metadata.empty else pd.Series([], dtype=raw_ts_all.dtype)
    meta_ts_cmp = meta_ts_all.dt.tz_convert("UTC") if isinstance(meta_ts_all.dtype, pd.DatetimeTZDtype) else meta_ts_all

    per_sensor: dict[str, dict[str, Any]] = {}
    sensors_with_zero_sequences: list[str] = []
    sensors_missing_train: list[str] = []
    sensors_missing_validation: list[str] = []
    sensors_missing_test: list[str] = []
    sensors_with_sequences = 0

    for sid, ret in retention_by_sensor.items():
        s_meta_mask = (meta_sids == sid).to_numpy(dtype=bool) if not metadata.empty else np.zeros(0, dtype=bool)
        s_splits = splits.loc[s_meta_mask] if s_meta_mask.any() else pd.Series([], dtype="string")
        n_tr = int((s_splits == "train").sum())
        n_va = int((s_splits == "validation").sum())
        n_te = int((s_splits == "test").sum())

        s_raw_ts = raw_ts_cmp.loc[(raw_sids == sid).to_numpy(dtype=bool)]
        if boundary_mode == "global_timestamp" and global_t_train_end is not None:
            t_tr_end = global_t_train_end
            t_va_end = global_t_val_end
            raw_tr = int((s_raw_ts <= t_tr_end).sum())
            raw_va = int(((s_raw_ts > t_tr_end) & (s_raw_ts <= t_va_end)).sum()) if t_va_end is not None else 0
            raw_te = int((s_raw_ts > (t_va_end if t_va_end is not None else t_tr_end)).sum())
        elif s_meta_mask.any():
            s_meta_ts = meta_ts_cmp.loc[s_meta_mask]
            s_tr_ts = s_meta_ts.loc[(s_splits == "train").to_numpy(dtype=bool)]
            s_va_ts = s_meta_ts.loc[(s_splits == "validation").to_numpy(dtype=bool)]
            s_te_ts = s_meta_ts.loc[(s_splits == "test").to_numpy(dtype=bool)]
            if not s_tr_ts.empty:
                t_tr_end = s_tr_ts.max()
                t_va_end = s_va_ts.max() if not s_va_ts.empty else None
                raw_tr = int((s_raw_ts <= t_tr_end).sum())
                raw_va = int(((s_raw_ts > t_tr_end) & (s_raw_ts <= t_va_end)).sum()) if t_va_end is not None else 0
                raw_te = int((s_raw_ts > (t_va_end if t_va_end is not None else t_tr_end)).sum()) if not s_te_ts.empty else 0
            else:
                raw_tr, raw_va, raw_te = 0, 0, 0
        else:
            raw_tr, raw_va, raw_te = 0, 0, 0

        valid_seq = int(ret["valid_sequences"])
        zero_seq = valid_seq == 0
        zero_tr = n_tr == 0
        zero_va = n_va == 0
        zero_te = n_te == 0

        if valid_seq > 0:
            sensors_with_sequences += 1
        else:
            sensors_with_zero_sequences.append(sid)
        if zero_tr:
            sensors_missing_train.append(sid)
        if zero_va:
            sensors_missing_validation.append(sid)
        if zero_te:
            sensors_missing_test.append(sid)

        per_sensor[sid] = {
            **ret,
            "split_counts": {"train": n_tr, "validation": n_va, "test": n_te},
            "raw_rows_per_split_period": {
                "train": raw_tr,
                "validation": raw_va,
                "test": raw_te,
            },
            "zero_split_flags": {
                "zero_sequences": zero_seq,
                "zero_train": zero_tr,
                "zero_validation": zero_va,
                "zero_test": zero_te,
                "excluded_by_split_boundary": {
                    "train": raw_tr == 0,
                    "validation": raw_va == 0,
                    "test": raw_te == 0,
                },
            },
        }

    global_counts = _build_split_counts(splits)
    if len(metadata) == 0:
        eval_status = "no_sequences"
    elif global_counts["test"] == 0:
        eval_status = "empty_test_split"
    elif sensors_missing_test:
        eval_status = "partial_zero_test_sensors"
    else:
        eval_status = "complete"

    has_partial = bool(global_counts["test"] > 0 and len(sensors_missing_test) > 0)
    network_summary = {
        "total_raw_sensors": len(retention_by_sensor),
        "sensors_with_sequences": sensors_with_sequences,
        "sensors_with_zero_sequences": sensors_with_zero_sequences,
        "sensors_missing_train": sensors_missing_train,
        "sensors_missing_validation": sensors_missing_validation,
        "sensors_missing_test": sensors_missing_test,
        "global_split_counts": global_counts,
        "has_partial_sensor_coverage": has_partial,
        "evaluation_coverage_status": eval_status,
    }
    return {
        "per_sensor_diagnostics": per_sensor,
        "network_coverage_summary": network_summary,
    }


def _summarize_matrix_sensor_coverage(
    condition_consistency: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate sensor and evaluation coverage status across condition entries."""
    if not condition_consistency:
        return {
            "total_raw_sensors": 0,
            "evaluation_coverage_status": "unknown",
            "has_partial_sensor_coverage": False,
            "sensors_with_zero_sequences_anywhere": [],
            "sensors_missing_test_anywhere": [],
            "partial_conditions": [],
            "condition_coverage_statuses": {},
        }

    total_sensors = max(
        int(c.get("network_coverage_summary", {}).get("total_raw_sensors", 0))
        for c in condition_consistency
    )
    zero_seq_union = sorted(
        {
            sid
            for c in condition_consistency
            for sid in c.get("network_coverage_summary", {}).get("sensors_with_zero_sequences", [])
        }
    )
    missing_test_union = sorted(
        {
            sid
            for c in condition_consistency
            for sid in c.get("network_coverage_summary", {}).get("sensors_missing_test", [])
        }
    )
    partial_conds: list[str] = []
    statuses: dict[str, str] = {}
    for c in condition_consistency:
        cond_key = f"avail={_format_availability_tag(float(c['availability']))}|imp={c['imputation']}|mask_seed={int(c.get('mask_seed', 42))}"
        st = str(c.get("evaluation_coverage_status", c.get("network_coverage_summary", {}).get("evaluation_coverage_status", "unknown")))
        statuses[cond_key] = st
        if st == "partial_zero_test_sensors":
            partial_conds.append(cond_key)

    status_vals = set(statuses.values())
    has_partial = len(partial_conds) > 0
    if has_partial:
        overall = "partial_zero_test_sensors"
    elif status_vals == {"no_sequences"}:
        overall = "no_sequences"
    elif "empty_test_split" in status_vals:
        overall = "empty_test_split"
    elif status_vals <= {"complete", "no_sequences"} and "complete" in status_vals:
        overall = "complete"
    else:
        overall = sorted(status_vals)[0] if status_vals else "unknown"

    return {
        "total_raw_sensors": total_sensors,
        "evaluation_coverage_status": overall,
        "has_partial_sensor_coverage": has_partial,
        "sensors_with_zero_sequences_anywhere": zero_seq_union,
        "sensors_missing_test_anywhere": missing_test_union,
        "partial_conditions": sorted(partial_conds),
        "condition_coverage_statuses": statuses,
    }


def _keys_equal(meta_a: pd.DataFrame, meta_b: pd.DataFrame) -> bool:
    """Verify exact ordered equality of (sensor_id, target_timestamp) keys.

    Requires timezone-aware ``DatetimeTZDtype`` timestamps on both sides and
    compares normalized UTC instants so equivalent timezone representations match
    while timezone-naive timestamps never compare equal.
    """
    if len(meta_a) != len(meta_b):
        return False

    ts_a = meta_a["target_timestamp"].reset_index(drop=True)
    ts_b = meta_b["target_timestamp"].reset_index(drop=True)
    if not isinstance(ts_a.dtype, pd.DatetimeTZDtype) or not isinstance(ts_b.dtype, pd.DatetimeTZDtype):
        return False

    norm_a = ts_a.dt.tz_convert("UTC")
    norm_b = ts_b.dt.tz_convert("UTC")
    return bool(
        meta_a["sensor_id"].astype("string").reset_index(drop=True).equals(
            meta_b["sensor_id"].astype("string").reset_index(drop=True)
        )
        and norm_a.equals(norm_b)
    )


def _atomic_write_text(path: Path, text: str) -> None:
    """Write text atomically via a temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _write_json_file(path: Path, payload: dict[str, Any]) -> None:
    serialized = json.dumps(payload, indent=2, default=str)
    _atomic_write_text(path, serialized)


def _format_datetime_column_for_csv(series: pd.Series, column_name: str) -> pd.Series:
    """Serialize a timezone-aware datetime column to ISO-8601 strings without mutating input."""
    if not isinstance(series.dtype, pd.DatetimeTZDtype):
        raise ValueError(
            f"Column '{column_name}' has timezone-naive datetime dtype '{series.dtype}'; "
            "timezone-aware timestamps are required for CSV serialization."
        )
    if str(series.dtype.tz).upper() == "UTC":
        return series.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return pd.Series(
        [ts.isoformat() if pd.notna(ts) else np.nan for ts in series],
        index=series.index,
        dtype="object",
        name=column_name,
    )


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write DataFrame CSV atomically via temporary file and os.replace."""
    df_out = df.copy()
    for col in df_out.columns:
        if pd.api.types.is_datetime64_any_dtype(df_out[col].dtype):
            df_out[col] = _format_datetime_column_for_csv(df_out[col], str(col))

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        df_out.to_csv(tmp_path, index=False)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _cleanup_tf_memory() -> None:
    tf.keras.backend.clear_session()
    gc.collect()


def _unlink_cell_outputs(
    *paths: Path | None,
) -> None:
    for p in paths:
        if p is not None and p.exists() and p.is_file():
            p.unlink(missing_ok=True)


def _validate_matrix_selectors(
    *,
    avail_list: list[float],
    imp_list: list[str],
    model_list: list[str],
    seed_list: list[int],
) -> None:
    """Validate non-empty, unique, in-range matrix selectors before creating directories."""
    if not avail_list:
        raise ValueError("availabilities cannot be empty.")
    if not imp_list:
        raise ValueError("imputations cannot be empty.")
    if not model_list:
        raise ValueError("models cannot be empty.")
    if not seed_list:
        raise ValueError("run_seeds cannot be empty.")

    seen_avails: set[float] = set()
    seen_avail_tags: set[str] = set()
    for avail in avail_list:
        if not np.isfinite(avail) or not (0.0 < float(avail) <= 1.0):
            raise ValueError(f"availability must be in (0.0, 1.0], got {avail!r}.")
        val = float(avail)
        tag = _format_availability_tag(val)
        if val in seen_avails or tag in seen_avail_tags:
            raise ValueError(
                f"Duplicate or colliding availability value {avail!r} (tag={tag!r}) in availabilities."
            )
        seen_avails.add(val)
        seen_avail_tags.add(tag)

    if len(set(imp_list)) != len(imp_list):
        raise ValueError(f"Duplicate imputation values in imputations={imp_list!r}.")
    for imp in imp_list:
        if imp not in VALID_IMPUTATION_METHODS:
            raise ValueError(
                f"Unsupported imputation={imp!r}; expected one of {VALID_IMPUTATION_METHODS}."
            )

    if len(set(model_list)) != len(model_list):
        raise ValueError(f"Duplicate model names in models={model_list!r}.")
    for m_name in model_list:
        if m_name not in VALID_DL_MODELS:
            raise ValueError(
                f"Unsupported model={m_name!r}; expected one of {VALID_DL_MODELS}."
            )

    if len(set(seed_list)) != len(seed_list):
        raise ValueError(f"Duplicate random seeds in run_seeds={seed_list!r}.")


def _build_reproduction_assumptions(
    *,
    config: dict[str, Any],
    model_names: list[str] | tuple[str, ...],
    mask_seed: int,
    run_seeds: list[int] | tuple[int, ...],
    kriging_mode: str,
    leakage_risks: list[str],
    adapter_provenance: dict[str, Any] | None = None,
) -> list[str]:
    """Build explicit list of implementation assumptions and paper deviations."""
    data_cfg = config.get("data", {})
    split_cfg = _resolve_section_config("split", config)
    scaling_cfg = _resolve_section_config("scaling", config)
    transform_cfg = _resolve_section_config("transform", config)
    seq_cfg = dict(config.get("models", {}).get("sequence", {}))

    assumptions = [
        f"Timezone convention: {data_cfg.get('timezone', 'UTC')} (provisional engineering convention; paper timezone is unconfirmed).",
        f"Numeric seeds: mask_seed={int(mask_seed)}, run_seeds={list(run_seeds)} (paper numeric seeds are unspecified).",
        "Availability levels (0.9, 0.6, 0.3) are interpreted as target DATA AVAILABILITY on observed rows per Results tables rather than Methods 'missing data' phrasing.",
        (
            f"Chronological split assumption: strategy={split_cfg.get('strategy')}, "
            f"boundary_mode={split_cfg.get('boundary_mode')}, "
            f"fractions=({split_cfg.get('train_fraction')}, {split_cfg.get('val_fraction')}, {split_cfg.get('test_fraction')})."
        ),
        f"Feature scaling assumption: {scaling_cfg.get('scope')} {scaling_cfg.get('method')} scaler fitted strictly on training sequences.",
        (
            f"Target transformation assumption: pm25_target={transform_cfg.get('pm25_target')}, "
            f"target_scaling={transform_cfg.get('target_scaling')}, "
            f"apply_duan_smearing={transform_cfg.get('apply_duan_smearing')}."
        ),
        f"Meteorological NaN policy inside 24h windows: {seq_cfg.get('met_nan_policy', 'drop')}.",
        f"Kriging variogram runner mode: {kriging_mode}.",
    ]
    if "lstm_am" in model_names:
        am_hp = _resolve_model_hyperparams("lstm_am", config)
        assumptions.append(
            "LSTM-AM Table 7 'Reshape to 64' is implemented as trainable per-timestep Dense("
            f"{am_hp.get('projection_units', 64)}) projection with attention_type={am_hp.get('attention_type', 'dot')!r} "
            f"and dropout_rate={am_hp.get('dropout_rate', 0.3)}."
        )
    if adapter_provenance and adapter_provenance.get("adapter_applied"):
        assumptions.append(
            "Wide-to-canonical PM2.5 adapter applied: "
            f"channel_rule={adapter_provenance.get('channel_rule')!r}, "
            f"dual_channel_required={adapter_provenance.get('dual_channel_required')}, "
            f"ab_qc_applied={adapter_provenance.get('ab_qc_applied')} "
            "(single-channel fallback and A/B saturation filtering remain unresolved)."
        )
    for risk in leakage_risks:
        assumptions.append(risk)
    return assumptions


CONDITION_CONFIG_KEYS: tuple[str, ...] = (
    "timezone",
    "timezone_is_provisional",
    "data_adapter",
    "sequence",
    "split",
    "scaling",
    "transform",
    "save_splits",
)


def _build_resolved_condition_configuration(
    config: dict[str, Any],
    *,
    adapter_provenance: dict[str, Any],
    save_splits: tuple[str, ...] | list[str],
) -> dict[str, Any]:
    """Build condition-shared configuration dict common across models and seeds."""
    split_cfg = _resolve_section_config("split", config)
    scaling_cfg = _resolve_section_config("scaling", config)
    transform_cfg = _resolve_section_config("transform", config)
    seq_cfg = dict(config.get("models", {}).get("sequence", {}))
    timezone_name = str(config.get("data", {}).get("timezone", "UTC"))
    return {
        "timezone": timezone_name,
        "timezone_is_provisional": bool(config.get("data", {}).get("timezone_is_provisional", True)),
        "data_adapter": adapter_provenance,
        "sequence": seq_cfg,
        "split": split_cfg,
        "scaling": scaling_cfg,
        "transform": transform_cfg,
        "save_splits": list(save_splits),
    }


def _has_nonempty_all_nonfinite_monitor_history(
    manifest: dict[str, Any],
    hist_payload: dict[str, Any],
) -> bool:
    """Return True iff recorded monitor history exists and has zero finite values."""
    history = hist_payload.get("history")
    if not isinstance(history, dict):
        return False
    monitor = (
        "val_loss"
        if bool(manifest.get("early_stopping_enabled", manifest.get("early_stopping_applied", False)))
        else "loss"
    )
    values = history.get(monitor)
    if not isinstance(values, list) or len(values) == 0:
        return False
    for val in values:
        if val is None:
            continue
        if isinstance(val, bool):
            return False
        try:
            if math.isfinite(float(val)):
                return False
        except (TypeError, ValueError):
            return False
    return True


def _validate_resumed_artifacts(
    cell_dir: Path,
    manifest: dict[str, Any],
    *,
    expected_identity: dict[str, Any],
    save_checkpoints: bool,
    require_full_configuration: bool = True,
) -> pd.DataFrame | None:
    """Validate manifest compatibility and artifact integrity before resuming a cell.

    Returns ``predictions`` DataFrame (``sensor_id``, ``target_timestamp``) for
    ``status == 'completed'``, or ``None`` for ``status == 'skipped_no_sequences'``.
    Raises ``ValueError`` on incompatible configuration or corrupted/missing files.
    """
    for field in ("dataset_path_resolved", "model", "imputation", "mask_seed", "run_seed", "is_synthetic", "kriging_variogram_mode"):
        if manifest.get(field) != expected_identity[field]:
            raise ValueError(
                f"Cannot resume '{cell_dir}': manifest '{field}' ({manifest.get(field)!r}) "
                f"does not match current run ({expected_identity[field]!r})."
            )
    if float(manifest.get("availability", -1.0)) != float(expected_identity["availability"]):
        raise ValueError(
            f"Cannot resume '{cell_dir}': manifest availability mismatch."
        )
    if require_full_configuration:
        if manifest.get("configuration") != expected_identity["configuration"]:
            raise ValueError(
                f"Cannot resume '{cell_dir}': manifest configuration differs from current run. "
                "Use overwrite=True or a separate output directory."
            )
    else:
        saved_cfg = manifest.get("configuration")
        expected_cfg = expected_identity["configuration"]
        if not isinstance(saved_cfg, dict):
            raise ValueError(
                f"Cannot resume '{cell_dir}': manifest configuration is missing or malformed."
            )
        for cfg_key in CONDITION_CONFIG_KEYS:
            if saved_cfg.get(cfg_key) != expected_cfg.get(cfg_key):
                raise ValueError(
                    f"Cannot resume '{cell_dir}': condition configuration '{cfg_key}' differs from current run."
                )
    saved_imp_params = manifest.get("imputation_leakage_audit", {}).get("effective_imputation_params")
    if saved_imp_params != expected_identity["effective_imputation_params"]:
        raise ValueError(
            f"Cannot resume '{cell_dir}': effective imputation parameters differ from current run."
        )

    status = manifest.get("status")
    if status == "skipped_no_sequences":
        if int(manifest.get("sequence_count", -1)) != 0:
            raise ValueError(f"Corrupted skipped_no_sequences manifest in '{cell_dir}'.")
        return None

    if status != "completed":
        raise ValueError(f"Cannot resume non-completed status={status!r} in '{cell_dir}'.")

    preds_path = cell_dir / "predictions.csv"
    history_path = cell_dir / "history.json"
    ckpt_path = cell_dir / "checkpoint.keras"

    if not preds_path.exists() or preds_path.stat().st_size == 0:
        raise ValueError(f"Missing or empty predictions.csv in '{cell_dir}' during resume.")
    try:
        pred_df = pd.read_csv(
            preds_path,
            dtype={
                "sensor_id": "string",
                "timestamp": "string",
                "target_timestamp": "string",
            },
            keep_default_na=True,
        )
    except Exception as exc:
        raise ValueError(f"Failed to read predictions.csv in '{cell_dir}': {exc}") from exc

    if tuple(pred_df.columns) != PREDICTION_COLUMNS:
        raise ValueError(
            f"Corrupted predictions.csv columns in '{cell_dir}': {list(pred_df.columns)}"
        )
    expected_rows = int(manifest.get("saved_prediction_rows", -1))
    if len(pred_df) != expected_rows:
        raise ValueError(
            f"predictions.csv row count ({len(pred_df)}) does not match manifest "
            f"saved_prediction_rows ({expected_rows}) in '{cell_dir}'."
        )
    if pred_df["sensor_id"].isna().any() or pred_df["timestamp"].isna().any() or pred_df["target_timestamp"].isna().any():
        raise ValueError(f"predictions.csv contains null keys or timestamps in '{cell_dir}'.")

    target_timezone = str(expected_identity["configuration"].get("timezone", "UTC"))
    tz_pattern = r"(?:Z|[+-]\d{2}:?\d{2})$"
    for ts_col in ("timestamp", "target_timestamp"):
        raw_str = pred_df[ts_col].astype("string").str.strip()
        if (raw_str == "").any():
            raise ValueError(f"predictions.csv contains blank '{ts_col}' values in '{cell_dir}'.")
        if not bool(raw_str.str.contains(tz_pattern, case=False, regex=True).all()):
            raise ValueError(
                f"predictions.csv contains timezone-naive '{ts_col}' values in '{cell_dir}'."
            )
        try:
            parsed_col = pd.to_datetime(raw_str, utc=True, format="ISO8601")
        except Exception as exc:
            raise ValueError(
                f"predictions.csv contains malformed '{ts_col}' values in '{cell_dir}': {exc}"
            ) from exc
        if parsed_col.isna().any():
            raise ValueError(f"predictions.csv contains null '{ts_col}' values in '{cell_dir}'.")
        if target_timezone.upper() != "UTC":
            parsed_col = parsed_col.dt.tz_convert(target_timezone)
        pred_df[ts_col] = parsed_col

    if not history_path.exists() or history_path.stat().st_size == 0:
        raise ValueError(f"Missing or empty history.json in '{cell_dir}' during resume.")
    try:
        hist_payload = json.loads(history_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupted history.json in '{cell_dir}': {exc}") from exc
    if not isinstance(hist_payload, dict) or not isinstance(hist_payload.get("history"), dict):
        raise ValueError(f"Invalid history.json structure in '{cell_dir}'.")

    ckpt_recorded = manifest.get("artifacts", {}).get("checkpoint_keras") is not None
    legitimate_no_ckpt = (
        not ckpt_recorded
        and manifest.get("best_epoch") is None
        and hist_payload.get("best_epoch") is None
        and _has_nonempty_all_nonfinite_monitor_history(manifest, hist_payload)
    )
    requires_ckpt = ckpt_recorded or (bool(save_checkpoints) and not legitimate_no_ckpt)
    if requires_ckpt:
        if not ckpt_path.exists() or ckpt_path.stat().st_size == 0:
            raise ValueError(f"Missing or empty checkpoint.keras in '{cell_dir}' during resume.")

    return pred_df[["sensor_id", "target_timestamp"]]


def _check_existing_cell_outputs(
    cell_dir: Path,
    *,
    expected_identity: dict[str, Any],
    save_checkpoints: bool,
    resume: bool,
    overwrite: bool,
) -> tuple[dict[str, Any], pd.DataFrame | None] | None:
    """Inspect cell_dir for resume eligibility, corruption, or overwrite conflicts."""
    manifest_path = cell_dir / "run_manifest.json"
    preds_path = cell_dir / "predictions.csv"
    history_path = cell_dir / "history.json"
    ckpt_path = cell_dir / "checkpoint.keras"

    if resume and manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                raise ValueError("Manifest JSON must be an object.")
        except Exception as exc:
            raise ValueError(f"Corrupted run_manifest.json at '{manifest_path}': {exc}") from exc

        status = manifest.get("status")
        if status in ("completed", "skipped_no_sequences"):
            resumed_keys = _validate_resumed_artifacts(
                cell_dir,
                manifest,
                expected_identity=expected_identity,
                save_checkpoints=save_checkpoints,
            )
            resumed = dict(manifest)
            resumed["runner_action"] = "resumed_skipped"
            return resumed, resumed_keys

        if status == "failed":
            # Allow --resume to re-attempt a previously failed cell cleanly
            _unlink_cell_outputs(manifest_path, preds_path, history_path, ckpt_path)
            return None

        raise ValueError(f"Unrecognized manifest status={status!r} in '{manifest_path}'.")

    existing = [p for p in (manifest_path, preds_path, history_path, ckpt_path) if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"Existing cell outputs found in '{cell_dir}' ({[p.name for p in existing]}). "
            "Pass overwrite=True or resume=True instead of silently overwriting."
        )

    if overwrite and existing:
        _unlink_cell_outputs(manifest_path, preds_path, history_path, ckpt_path)

    return None


def _load_existing_index_cells(index_path: Path) -> list[dict[str, Any]]:
    """Read previously recorded cell entries from experiment_index.json if present."""
    if not index_path.exists():
        return []
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("experiment_index.json must contain a JSON object.")
        cells = payload.get("cells", [])
        if not isinstance(cells, list):
            raise ValueError("experiment_index.json 'cells' must be a list.")
        return [c for c in cells if isinstance(c, dict)]
    except Exception as exc:
        raise ValueError(f"Corrupted experiment_index.json at '{index_path}': {exc}") from exc


def _inspect_omitted_condition_siblings(
    *,
    output_dir: Path,
    availability: float,
    imputation: str,
    mask_seed: int,
    current_pairs: set[tuple[str, int]],
    existing_index_cells: list[dict[str, Any]],
    sequence_count: int,
    expected_saved_keys: pd.DataFrame,
    shared_condition_config: dict[str, Any],
    dataset_path: str,
    is_synthetic: bool,
    kriging_variogram_mode: str,
    effective_imputation_params: dict[str, Any],
) -> tuple[dict[str, pd.DataFrame], int]:
    """Validate and summarize sibling cells omitted from the current model/seed selection.

    Scans both on-disk directories under ``avail_<avail>/mask_<mask_seed>/imp_<imp>``
    and prior ``experiment_index.json`` cell records so incremental ``--resume`` runs
    cannot drop or misreport completed or failed sibling cells.
    """
    candidates: dict[tuple[str, int], dict[str, Any] | None] = {}
    imp_dir = (
        output_dir
        / f"avail_{_format_availability_tag(availability)}"
        / f"mask_{int(mask_seed)}"
        / f"imp_{imputation}"
    )
    if imp_dir.exists() and imp_dir.is_dir():
        for m_dir in sorted(imp_dir.iterdir()):
            if not m_dir.is_dir() or not m_dir.name.startswith("model_"):
                continue
            sib_model = m_dir.name[len("model_") :]
            for s_dir in sorted(m_dir.iterdir()):
                if not s_dir.is_dir() or not s_dir.name.startswith("seed_"):
                    continue
                seed_suffix = s_dir.name[len("seed_") :]
                try:
                    sib_seed = int(seed_suffix)
                except ValueError as exc:
                    raise ValueError(
                        f"Malformed sibling seed directory '{s_dir}' during resume."
                    ) from exc
                pair = (sib_model, sib_seed)
                if pair not in current_pairs:
                    candidates.setdefault(pair, None)

    for rec in existing_index_cells:
        try:
            rec_avail = float(rec.get("availability", -1.0))
            rec_imp = str(rec.get("imputation", ""))
            rec_mseed = int(rec.get("mask_seed", -1))
            rec_model = str(rec.get("model", ""))
            rec_seed = int(rec.get("run_seed", -1))
        except (TypeError, ValueError):
            continue
        if (
            rec_avail == float(availability)
            and rec_imp == imputation
            and rec_mseed == int(mask_seed)
            and rec_model
            and rec_seed >= 0
        ):
            pair = (rec_model, rec_seed)
            if pair not in current_pairs:
                candidates[pair] = rec

    resolved_dataset_path = str(Path(dataset_path).resolve())
    verified_sibling_keys: dict[str, pd.DataFrame] = {}
    omitted_failed_count = 0

    for sib_model, sib_seed in sorted(candidates.keys(), key=lambda x: (x[1], x[0])):
        index_rec = candidates[(sib_model, sib_seed)]
        sib_dir = _cell_output_dir(
            output_dir,
            availability=availability,
            mask_seed=mask_seed,
            imputation=imputation,
            model_name=sib_model,
            run_seed=sib_seed,
        )
        manifest_path = sib_dir / "run_manifest.json"
        if not manifest_path.exists():
            rec_status = index_rec.get("status") if isinstance(index_rec, dict) else None
            if rec_status == "failed":
                omitted_failed_count += 1
                continue
            if rec_status == "skipped_no_sequences":
                if sequence_count != 0:
                    raise ValueError(
                        f"Sibling cell '{sib_dir}' recorded 'skipped_no_sequences' while current run has {sequence_count} sequences."
                    )
                continue
            raise ValueError(
                f"Incomplete or missing sibling artifacts at '{sib_dir}' (missing run_manifest.json) during resume."
            )

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                raise ValueError("Manifest JSON must be an object.")
        except Exception as exc:
            raise ValueError(
                f"Corrupted sibling run_manifest.json at '{manifest_path}' during resume: {exc}"
            ) from exc

        sib_status = manifest.get("status")
        if sib_status == "failed":
            if "dataset_path_resolved" in manifest and manifest["dataset_path_resolved"] != resolved_dataset_path:
                raise ValueError(
                    f"Cannot resume condition with sibling '{sib_dir}': dataset path mismatch."
                )
            if "imputation" in manifest and manifest["imputation"] != imputation:
                raise ValueError(
                    f"Cannot resume condition with sibling '{sib_dir}': imputation mismatch."
                )
            if "mask_seed" in manifest and int(manifest["mask_seed"]) != int(mask_seed):
                raise ValueError(
                    f"Cannot resume condition with sibling '{sib_dir}': mask_seed mismatch."
                )
            if "is_synthetic" in manifest and bool(manifest["is_synthetic"]) != bool(is_synthetic):
                raise ValueError(
                    f"Cannot resume condition with sibling '{sib_dir}': synthetic flag mismatch."
                )
            omitted_failed_count += 1
            continue

        sib_cfg = dict(shared_condition_config)
        sib_save_ckpt = bool(
            manifest.get("configuration", {}).get("save_checkpoints", False)
            or manifest.get("artifacts", {}).get("checkpoint_keras") is not None
        )
        sib_cfg["save_checkpoints"] = sib_save_ckpt
        sib_identity = {
            "dataset_path_resolved": resolved_dataset_path,
            "model": sib_model,
            "imputation": imputation,
            "availability": float(availability),
            "mask_seed": int(mask_seed),
            "run_seed": int(sib_seed),
            "is_synthetic": bool(is_synthetic),
            "kriging_variogram_mode": kriging_variogram_mode,
            "configuration": sib_cfg,
            "effective_imputation_params": effective_imputation_params,
        }

        if sib_status == "skipped_no_sequences":
            _validate_resumed_artifacts(
                sib_dir,
                manifest,
                expected_identity=sib_identity,
                save_checkpoints=False,
                require_full_configuration=False,
            )
            if sequence_count != 0:
                raise ValueError(
                    f"Sibling cell '{sib_dir}' has status='skipped_no_sequences' while current run generated {sequence_count} sequences."
                )
            continue

        if sib_status != "completed":
            raise ValueError(
                f"Cannot verify sibling cell '{sib_dir}' with status={sib_status!r} during resume."
            )

        if sequence_count == 0:
            raise ValueError(
                f"Sibling cell '{sib_dir}' has status='completed' while current run generated 0 sequences."
            )

        sib_keys = _validate_resumed_artifacts(
            sib_dir,
            manifest,
            expected_identity=sib_identity,
            save_checkpoints=sib_save_ckpt,
            require_full_configuration=False,
        )
        if sib_keys is None or not _keys_equal(sib_keys, expected_saved_keys):
            raise ValueError(
                f"Sibling cell '{sib_dir}' prediction keys do not match expected condition target keys."
            )
        verified_sibling_keys[f"{sib_model}_seed{sib_seed}"] = sib_keys

    return verified_sibling_keys, omitted_failed_count


def _execute_prepared_cell(
    *,
    model_name: str,
    availability: float,
    imputation: str,
    mask_seed: int,
    run_seed: int,
    raw_df: pd.DataFrame,
    mask: pd.DataFrame,
    mask_summary: dict[str, Any],
    est_meta: dict[str, Any],
    leakage_audit: dict[str, Any],
    split_audit: dict[str, Any],
    sensor_diagnostics: dict[str, Any],
    kriging_variogram_mode: str,
    require_full_sensor_coverage: bool = False,
    adapter_provenance: dict[str, Any],
    seed_provenance: dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    metadata: pd.DataFrame,
    splits: pd.Series,
    expected_condition_keys: pd.DataFrame,
    config: dict[str, Any],
    dataset_path: str,
    is_synthetic: bool,
    output_dir: Path,
    save_splits: tuple[str, ...],
    save_checkpoints: bool,
    resume: bool,
    overwrite: bool,
    verbose: int,
) -> tuple[dict[str, Any], pd.DataFrame | None]:
    """Execute one model cell on already-prepared sequences, splits, and metadata."""
    cell_dir = _cell_output_dir(
        output_dir,
        availability=availability,
        mask_seed=mask_seed,
        imputation=imputation,
        model_name=model_name,
        run_seed=run_seed,
    )
    cell_id = _format_cell_id(
        availability=availability,
        mask_seed=mask_seed,
        imputation=imputation,
        model_name=model_name,
        run_seed=run_seed,
    )

    resolved_model_hp = _resolve_model_hyperparams(model_name, config)
    resolved_dataset_path = str(Path(dataset_path).resolve())

    resolved_configuration = {
        **_build_resolved_condition_configuration(
            config,
            adapter_provenance=adapter_provenance,
            save_splits=save_splits,
        ),
        "model_hyperparams": resolved_model_hp,
        "save_checkpoints": bool(save_checkpoints),
    }

    expected_identity = {
        "dataset_path_resolved": resolved_dataset_path,
        "model": model_name,
        "imputation": imputation,
        "availability": float(availability),
        "mask_seed": int(mask_seed),
        "run_seed": int(run_seed),
        "is_synthetic": bool(is_synthetic),
        "kriging_variogram_mode": kriging_variogram_mode,
        "configuration": resolved_configuration,
        "effective_imputation_params": leakage_audit["effective_imputation_params"],
    }

    resumed_result = _check_existing_cell_outputs(
        cell_dir,
        expected_identity=expected_identity,
        save_checkpoints=save_checkpoints,
        resume=resume,
        overwrite=overwrite,
    )
    if resumed_result is not None:
        return resumed_result

    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    manifest_path = cell_dir / "run_manifest.json"
    preds_path = cell_dir / "predictions.csv"
    history_path = cell_dir / "history.json"
    ckpt_file = cell_dir / "checkpoint.keras" if save_checkpoints else None

    reproduction_assumptions = _build_reproduction_assumptions(
        config=config,
        model_names=[model_name],
        mask_seed=mask_seed,
        run_seeds=[run_seed],
        kriging_mode=kriging_variogram_mode,
        leakage_risks=leakage_audit["unresolved_risks"],
        adapter_provenance=adapter_provenance,
    )

    base_manifest: dict[str, Any] = {
        "cell_id": cell_id,
        "model": model_name,
        "imputation": imputation,
        "availability": float(availability),
        "mask_seed": int(mask_seed),
        "run_seed": int(run_seed),
        "seed_provenance": dict(seed_provenance),
        "dataset_path": str(dataset_path),
        "dataset_path_resolved": resolved_dataset_path,
        "is_synthetic": bool(is_synthetic),
        "kriging_variogram_mode": kriging_variogram_mode,
        "require_full_sensor_coverage": bool(require_full_sensor_coverage),
        "data_adapter": adapter_provenance,
        "purpose": (
            "SYNTHETIC SOFTWARE-TESTING ONLY (not research results)."
            if is_synthetic
            else "Research experiment output (subject to documented reproduction assumptions)."
        ),
        "started_at_utc": started_utc,
        "software_versions": _software_versions(),
        "mask_summary": mask_summary,
        "estimator_meta": {
            k: v for k, v in est_meta.items() if k != "observations_used_per_imputed_row"
        },
        "imputation_leakage_audit": leakage_audit,
        "split_temporal_audit": split_audit,
        "evaluation_coverage_status": sensor_diagnostics["network_coverage_summary"]["evaluation_coverage_status"],
        "network_coverage_summary": sensor_diagnostics["network_coverage_summary"],
        "per_sensor_diagnostics": sensor_diagnostics["per_sensor_diagnostics"],
        "reproduction_assumptions": reproduction_assumptions,
        "configuration": resolved_configuration,
    }

    if len(X) == 0 or metadata.empty:
        cell_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            **base_manifest,
            "status": "skipped_no_sequences",
            "sequence_count": 0,
            "split_counts": {label: 0 for label in SPLIT_LABELS},
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "runner_action": "skipped_no_sequences",
        }
        _write_json_file(manifest_path, manifest)
        return manifest, None

    if not _keys_equal(metadata, expected_condition_keys):
        raise ValueError(
            f"Metadata keys for cell '{cell_id}' do not match shared condition keys."
        )

    try:
        save_mask = splits.isin(list(save_splits)).to_numpy(dtype=bool)
        if not save_mask.any():
            raise ValueError(
                f"No samples present in requested save_splits={list(save_splits)} for cell '{cell_id}'."
            )

        train_result = train_deep_learning_model(
            model_name,
            X,
            y,
            metadata,
            config=config,
            splits=splits,
            raw_df=raw_df,
            mask=mask,
            checkpoint_path=ckpt_file,
            overwrite_checkpoint=overwrite,
            run_seed=run_seed,
            verbose=verbose,
        )

        selected_meta = metadata.loc[save_mask].copy()
        selected_y = y[save_mask]
        selected_splits = splits.loc[save_mask]

        preds_orig = predict_original_units(
            train_result["model"],
            X[save_mask],
            train_result["scaler_state"],
            train_result["target_state"],
            batch_size=int(train_result["batch_size"]),
        )

        pred_df = format_predictions(
            selected_meta,
            selected_y,
            preds_orig,
            model_name=model_name,
            imputation=imputation,
            availability=availability,
            run_seed=run_seed,
            split=selected_splits,
            raw_df=raw_df,
            mask=mask,
            scale="original",
        )

        expected_selected_keys = expected_condition_keys.loc[save_mask]
        if not _keys_equal(pred_df, expected_selected_keys):
            raise ValueError(
                f"Prediction keys for cell '{cell_id}' diverge from shared condition target keys."
            )

        # Persist predictions and history atomically BEFORE writing completed manifest
        cell_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_csv(pred_df, preds_path)
        es_enabled = bool(
            train_result.get("early_stopping_enabled", train_result["early_stopping_applied"])
        )
        es_triggered = bool(train_result.get("early_stopping_triggered", False))
        es_stopped_epoch = train_result.get("stopped_epoch")
        es_best_epoch = train_result.get("best_epoch")

        _write_json_file(
            history_path,
            {
                "cell_id": cell_id,
                "epochs_trained": train_result["epochs_trained"],
                "early_stopping_applied": train_result["early_stopping_applied"],
                "early_stopping_enabled": es_enabled,
                "early_stopping_triggered": es_triggered,
                "stopped_epoch": es_stopped_epoch,
                "best_epoch": es_best_epoch,
                "history": train_result["history"],
            },
        )

        raw_ckpt_path = train_result.get("checkpoint_path")
        saved_ckpt_path = (
            str(raw_ckpt_path)
            if (ckpt_file is not None and raw_ckpt_path is not None and Path(raw_ckpt_path).exists())
            else None
        )

        manifest = {
            **base_manifest,
            "status": "completed",
            "runner_action": "executed",
            "sequence_count": int(len(X)),
            "split_counts": _build_split_counts(splits),
            "saved_prediction_rows": int(len(pred_df)),
            "epochs_trained": int(train_result["epochs_trained"]),
            "early_stopping_applied": bool(train_result["early_stopping_applied"]),
            "early_stopping_enabled": es_enabled,
            "early_stopping_triggered": es_triggered,
            "stopped_epoch": es_stopped_epoch,
            "best_epoch": es_best_epoch,
            "scaler_state": train_result["scaler_state"],
            "target_state": train_result["target_state"],
            "artifacts": {
                "predictions_csv": str(preds_path),
                "history_json": str(history_path),
                "checkpoint_keras": saved_ckpt_path,
            },
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        _write_json_file(manifest_path, manifest)
        return manifest, pred_df[["sensor_id", "target_timestamp"]]
    except Exception as exc:
        # Remove any partial artifacts before recording failed manifest
        _unlink_cell_outputs(preds_path, history_path, ckpt_file)
        cell_dir.mkdir(parents=True, exist_ok=True)
        failed_manifest = {
            **base_manifest,
            "status": "failed",
            "runner_action": "failed",
            "sequence_count": int(len(X)),
            "split_counts": _build_split_counts(splits),
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        _write_json_file(manifest_path, failed_manifest)
        raise
    finally:
        _cleanup_tf_memory()


def _merge_experiment_index(
    *,
    index_path: Path,
    new_payload: dict[str, Any],
) -> dict[str, Any]:
    """Merge existing experiment_index.json records with new cells/conditions on resume."""
    try:
        existing = json.loads(index_path.read_text(encoding="utf-8"))
        if not isinstance(existing, dict):
            raise ValueError("experiment_index.json must contain a JSON object.")
    except Exception as exc:
        raise ValueError(f"Corrupted experiment_index.json at '{index_path}': {exc}") from exc

    if existing.get("dataset_path_resolved") != new_payload["dataset_path_resolved"]:
        raise ValueError(
            "Cannot resume experiment_index.json from a different dataset path: "
            f"{existing.get('dataset_path_resolved')!r} vs {new_payload['dataset_path_resolved']!r}."
        )
    if bool(existing.get("is_synthetic")) != bool(new_payload["is_synthetic"]):
        raise ValueError("Cannot mix synthetic and non-synthetic runs in the same experiment_index.json.")
    if existing.get("data_adapter") is not None and existing.get("data_adapter") != new_payload.get("data_adapter"):
        raise ValueError("Cannot resume experiment_index.json with incompatible data_adapter provenance.")

    merged_cells_map: dict[str, dict[str, Any]] = {}
    for cell in existing.get("cells", []):
        cid = cell.get("cell_id")
        if cid:
            merged_cells_map[str(cid)] = cell
    for cell in new_payload["cells"]:
        cid = cell.get("cell_id")
        if cid:
            merged_cells_map[str(cid)] = cell
    merged_cells = list(merged_cells_map.values())

    cond_map: dict[tuple[float, str, int], dict[str, Any]] = {}
    for cond in existing.get("condition_consistency", []):
        key = (
            float(cond["availability"]),
            str(cond["imputation"]),
            int(cond.get("mask_seed", existing.get("mask_seed", 42))),
        )
        cond_map[key] = cond
    for cond in new_payload["condition_consistency"]:
        key = (
            float(cond["availability"]),
            str(cond["imputation"]),
            int(cond.get("mask_seed", new_payload["mask_seed"])),
        )
        cond_map[key] = cond
    merged_conditions = list(cond_map.values())
    for cond in merged_conditions:
        c_avail = float(cond["availability"])
        c_imp = str(cond["imputation"])
        c_mseed = int(cond.get("mask_seed", new_payload["mask_seed"]))
        matching_cells = [
            c
            for c in merged_cells
            if float(c.get("availability", -1.0)) == c_avail
            and str(c.get("imputation", "")) == c_imp
            and int(c.get("mask_seed", c_mseed)) == c_mseed
        ]
        if matching_cells:
            non_skipped = [c for c in matching_cells if c.get("status") != "skipped_no_sequences"]
            completed_cells = [c for c in matching_cells if c.get("status") == "completed"]
            bad_cells = [
                c for c in matching_cells if c.get("status") not in ("completed", "skipped_no_sequences")
            ]
            expected_total = max(int(cond.get("expected_model_seed_count", 0)), len(non_skipped))
            verified_total = min(int(cond.get("verified_model_seed_count", 0)), len(completed_cells))
            cond["expected_model_seed_count"] = expected_total
            cond["verified_model_seed_count"] = verified_total
            if bad_cells or (expected_total > 0 and verified_total < expected_total):
                cond["keys_verified_identical"] = False
                cond["key_verification_status"] = "failed_or_incomplete"

    status_counts: dict[str, int] = {}
    for cm in merged_cells:
        st = str(cm.get("status", "unknown"))
        status_counts[st] = status_counts.get(st, 0) + 1

    all_risks = sorted(
        {
            risk
            for cond in merged_conditions
            for risk in cond.get("unresolved_risks", [])
        }
    )
    assumptions = sorted(
        set(existing.get("reproduction_assumptions", []))
        | set(new_payload.get("reproduction_assumptions", []))
    )

    merged = dict(new_payload)
    merged["availabilities"] = sorted(
        {float(c["availability"]) for c in merged_cells if "availability" in c}
        | set(new_payload["availabilities"])
    )
    merged["imputations"] = sorted(
        {str(c["imputation"]) for c in merged_cells if "imputation" in c}
        | set(new_payload["imputations"])
    )
    merged["models"] = sorted(
        {str(c["model"]) for c in merged_cells if "model" in c}
        | set(new_payload["models"])
    )
    merged["run_seeds"] = sorted(
        {int(c["run_seed"]) for c in merged_cells if "run_seed" in c}
        | set(new_payload["run_seeds"])
    )
    merged["strict_leakage_free"] = (
        len(all_risks) == 0
        and all(bool(c.get("strict_leakage_free", False)) for c in merged_conditions)
    )
    merged["unresolved_leakage_risks"] = all_risks
    merged["reproduction_assumptions"] = assumptions
    merged["total_cells"] = len(merged_cells)
    merged["status_counts"] = status_counts
    merged["condition_consistency"] = merged_conditions
    merged["sensor_coverage_summary"] = _summarize_matrix_sensor_coverage(merged_conditions)
    merged["cells"] = merged_cells
    return merged


def run_dl_experiment_cell(
    *,
    dataset_path: str | Path,
    availability: float,
    imputation: str,
    model_name: str,
    output_dir: str | Path,
    config: dict[str, Any] | None = None,
    mask_seed: int | None = None,
    run_seed: int | None = None,
    save_splits: tuple[str, ...] | list[str] | None = None,
    save_checkpoints: bool | None = None,
    kriging_variogram_mode: str | None = None,
    require_full_sensor_coverage: bool | None = None,
    is_synthetic: bool | None = None,
    resume: bool = False,
    overwrite: bool = False,
    verbose: int = 0,
) -> dict[str, Any]:
    """Run one deep-learning experiment cell from canonical CSV to saved artifacts."""
    results = run_dl_experiment_matrix(
        dataset_path=dataset_path,
        output_dir=output_dir,
        config=config,
        availabilities=[float(availability)],
        imputations=[str(imputation)],
        models=[str(model_name)],
        mask_seed=mask_seed,
        run_seeds=[int(run_seed)] if run_seed is not None else None,
        save_splits=save_splits,
        save_checkpoints=save_checkpoints,
        kriging_variogram_mode=kriging_variogram_mode,
        is_synthetic=is_synthetic,
        resume=resume,
        overwrite=overwrite,
        fail_fast=True,
        write_index=False,
        verbose=verbose,
    )
    return results["cells"][0]


def run_dl_experiment_matrix(
    *,
    dataset_path: str | Path,
    output_dir: str | Path,
    config: dict[str, Any] | None = None,
    availabilities: list[float] | tuple[float, ...] | None = None,
    imputations: list[str] | tuple[str, ...] | None = None,
    models: list[str] | tuple[str, ...] | None = None,
    mask_seed: int | None = None,
    run_seeds: list[int] | tuple[int, ...] | None = None,
    save_splits: list[str] | tuple[str, ...] | None = None,
    save_checkpoints: bool | None = None,
    kriging_variogram_mode: str | None = None,
    require_full_sensor_coverage: bool | None = None,
    is_synthetic: bool | None = None,
    resume: bool = False,
    overwrite: bool = False,
    fail_fast: bool = False,
    write_index: bool = True,
    verbose: int = 0,
) -> dict[str, Any]:
    """Execute a configured Member 4 DL experiment matrix with shared masks and splits.

    For each ``(availability, imputation)`` condition, generates one mask, runs
    imputation once, builds sequences once, and derives one chronological split
    so all models evaluate identical ``(sensor_id, target_timestamp)`` keys.
    """
    cfg = load_experiment_config(overrides=config)
    exp_cfg = dict(cfg.get("models", {}).get("experiment", {}))

    avail_list = [
        float(a)
        for a in (
            availabilities
            if availabilities is not None
            else exp_cfg.get("availabilities", cfg["missingness"]["availability_levels"])
        )
    ]
    imp_list = [
        str(m).lower()
        for m in (
            imputations
            if imputations is not None
            else exp_cfg.get("imputations", cfg["missingness"]["imputation_methods"])
        )
    ]
    model_list = [
        str(m).lower()
        for m in (models if models is not None else exp_cfg.get("dl_models", VALID_DL_MODELS))
    ]
    eff_mask_seed, mask_seed_source = resolve_mask_seed(cfg, mask_seed)
    seed_list, run_seed_source = resolve_run_seeds(cfg, run_seeds)
    eff_save_splits = tuple(
        str(s)
        for s in (save_splits if save_splits is not None else exp_cfg.get("save_splits", ["test"]))
    )
    eff_save_checkpoints = bool(
        save_checkpoints
        if save_checkpoints is not None
        else exp_cfg.get("save_checkpoints", True)
    )
    if require_full_sensor_coverage is not None and not isinstance(require_full_sensor_coverage, bool):
        raise ValueError(
            f"require_full_sensor_coverage must be a boolean or None, got {require_full_sensor_coverage!r}."
        )
    eff_require_full_coverage = bool(
        require_full_sensor_coverage
        if require_full_sensor_coverage is not None
        else exp_cfg.get("require_full_sensor_coverage", False)
    )
    eff_kriging_mode = str(
        kriging_variogram_mode
        if kriging_variogram_mode is not None
        else exp_cfg.get("kriging_variogram_mode", "config_default")
    )

    _validate_matrix_selectors(
        avail_list=avail_list,
        imp_list=imp_list,
        model_list=model_list,
        seed_list=seed_list,
    )
    if not eff_save_splits or not set(eff_save_splits).issubset(set(SPLIT_LABELS)):
        raise ValueError(f"Invalid save_splits={eff_save_splits!r}; expected subset of {SPLIT_LABELS}.")

    eff_cfg = _apply_kriging_variogram_mode(cfg, eff_kriging_mode)
    seq_cfg = dict(eff_cfg.get("models", {}).get("sequence", {}))
    split_cfg = _resolve_section_config("split", eff_cfg)
    lookback = int(seq_cfg.get("lookback_hours", 24))
    horizon = int(seq_cfg.get("horizon_hours", 1))
    timezone_name = str(eff_cfg["data"]["timezone"])

    raw_df, adapter_provenance = load_canonical_or_wide_dataset(
        dataset_path,
        config=eff_cfg,
        timezone=timezone_name,
    )
    synthetic_flag = _infer_is_synthetic(dataset_path, raw_df, eff_cfg, is_synthetic)

    # Canonical continuous elapsed-time target spine shared across all conditions & models
    # when boundary_mode == "global_timestamp".
    frequency = str(eff_cfg.get("data", {}).get("frequency", "1h"))
    eligible_target_ts = build_eligible_target_timestamps(
        raw_df,
        lookback=lookback,
        horizon=horizon,
        frequency=frequency,
    )

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    index_path = out_root / "experiment_index.json"
    if index_path.exists() and not overwrite and not resume:
        raise FileExistsError(
            f"Experiment index already exists at '{index_path}'. "
            "Pass overwrite=True or resume=True instead of silently overwriting."
        )
    existing_index_cells = (
        _load_existing_index_cells(index_path) if (resume and not overwrite) else []
    )
    shared_condition_config = _build_resolved_condition_configuration(
        eff_cfg,
        adapter_provenance=adapter_provenance,
        save_splits=eff_save_splits,
    )
    current_pairs = {(m_name, int(r_seed)) for r_seed in seed_list for m_name in model_list}

    matrix_started = time.perf_counter()
    cell_manifests: list[dict[str, Any]] = []
    condition_consistency: list[dict[str, Any]] = []

    for avail in avail_list:
        mask = generate_missing_mask(raw_df, availability=avail, seed=eff_mask_seed, config=eff_cfg)
        masked_df = apply_missing_mask(raw_df, mask)
        if not masked_df["pm25_observed"].equals(raw_df["pm25_observed"]):
            raise AssertionError("Mask application must preserve original 'pm25_observed'.")
        mask_summary = summarize_mask(raw_df, mask)

        for imp_method in imp_list:
            leakage_audit = audit_imputation_leakage(imp_method, eff_cfg)
            imputed_df, est_meta = impute_pm25_with_diagnostics(
                masked_df, method=imp_method, config=eff_cfg
            )
            X, y, metadata = build_sequences(
                imputed_df,
                lookback=lookback,
                horizon=horizon,
                config=eff_cfg,
                mask=mask,
            )
            splits = assign_chronological_splits(
                metadata,
                config=eff_cfg,
                reference_timestamps=(
                    eligible_target_ts
                    if str(split_cfg.get("boundary_mode", "global_timestamp")).lower() == "global_timestamp"
                    else None
                ),
            )
            split_audit = audit_split_temporal_separation(metadata, splits)
            if split_audit["has_temporal_overlap"]:
                leakage_audit = deepcopy(leakage_audit)
                leakage_audit["strict_leakage_free"] = False
                leakage_audit["unresolved_risks"].extend(split_audit["warnings"])

            ref_spine = (
                eligible_target_ts
                if str(split_cfg.get("boundary_mode", "global_timestamp")).lower() == "global_timestamp"
                else None
            )
            sensor_diagnostics = compute_per_sensor_split_diagnostics(
                raw_df=raw_df,
                imputed_df=imputed_df,
                metadata=metadata,
                splits=splits,
                mask=mask,
                lookback=lookback,
                horizon=horizon,
                config=eff_cfg,
                reference_timestamps=ref_spine,
                split_audit=split_audit,
            )
            cov_summary = sensor_diagnostics["network_coverage_summary"]
            if cov_summary["evaluation_coverage_status"] == "partial_zero_test_sensors":
                if eff_require_full_coverage:
                    raise ValueError(
                        f"Partial sensor coverage rejected (require_full_sensor_coverage=True) "
                        f"for avail={avail}, imputation={imp_method}: "
                        f"sensors missing test sequences={cov_summary['sensors_missing_test']}."
                    )
                warnings.warn(
                    f"PARTIAL_SENSOR_COVERAGE (avail={avail}, imputation={imp_method}): "
                    f"sensors missing test sequences={cov_summary['sensors_missing_test']}. "
                    "Evaluation coverage marked 'partial_zero_test_sensors'.",
                    UserWarning,
                    stacklevel=2,
                )

            expected_keys = (
                metadata[["sensor_id", "target_timestamp"]].copy()
                if not metadata.empty
                else pd.DataFrame(
                    {
                        "sensor_id": pd.Series([], dtype="string"),
                        "target_timestamp": pd.Series([], dtype=raw_df["timestamp"].dtype),
                    }
                )
            )
            save_mask = splits.isin(list(eff_save_splits)).to_numpy(dtype=bool)
            expected_saved_keys = expected_keys.loc[save_mask]

            cond_pred_keys: dict[str, pd.DataFrame] = {}
            any_cell_failed = False
            expected_cells_per_condition = len(seed_list) * len(model_list)

            if resume and not overwrite:
                sib_keys_map, sib_failed_count = _inspect_omitted_condition_siblings(
                    output_dir=out_root,
                    availability=avail,
                    imputation=imp_method,
                    mask_seed=eff_mask_seed,
                    current_pairs=current_pairs,
                    existing_index_cells=existing_index_cells,
                    sequence_count=int(len(X)),
                    expected_saved_keys=expected_saved_keys,
                    shared_condition_config=shared_condition_config,
                    dataset_path=str(dataset_path),
                    is_synthetic=synthetic_flag,
                    kriging_variogram_mode=eff_kriging_mode,
                    effective_imputation_params=leakage_audit["effective_imputation_params"],
                )
                cond_pred_keys.update(sib_keys_map)
                if sib_failed_count > 0:
                    any_cell_failed = True
                expected_cells_per_condition += len(sib_keys_map) + sib_failed_count

            for r_seed in seed_list:
                for m_name in model_list:
                    try:
                        cell_manifest, cell_keys = _execute_prepared_cell(
                            model_name=m_name,
                            availability=avail,
                            imputation=imp_method,
                            mask_seed=eff_mask_seed,
                            run_seed=r_seed,
                            raw_df=raw_df,
                            mask=mask,
                            mask_summary=mask_summary,
                            est_meta=est_meta,
                            leakage_audit=leakage_audit,
                            split_audit=split_audit,
                            sensor_diagnostics=sensor_diagnostics,
                            kriging_variogram_mode=eff_kriging_mode,
                            require_full_sensor_coverage=eff_require_full_coverage,
                            adapter_provenance=adapter_provenance,
                            seed_provenance={
                                "mask_seed": eff_mask_seed,
                                "mask_seed_source": mask_seed_source,
                                "run_seed": r_seed,
                                "run_seed_source": run_seed_source,
                            },
                            X=X,
                            y=y,
                            metadata=metadata,
                            splits=splits,
                            expected_condition_keys=expected_keys,
                            config=eff_cfg,
                            dataset_path=str(dataset_path),
                            is_synthetic=synthetic_flag,
                            output_dir=out_root,
                            save_splits=eff_save_splits,
                            save_checkpoints=eff_save_checkpoints,
                            resume=resume,
                            overwrite=overwrite,
                            verbose=verbose,
                        )
                        cell_manifests.append(cell_manifest)
                        if cell_keys is not None:
                            if not _keys_equal(cell_keys, expected_saved_keys):
                                raise ValueError(
                                    f"Cell '{cell_manifest['cell_id']}' prediction keys do not match "
                                    "expected condition target keys."
                                )
                            cond_pred_keys[f"{m_name}_seed{r_seed}"] = cell_keys
                    except (FileExistsError, ValueError) as exc:
                        # Propagate resume/overwrite/config conflicts loudly unless it's a training-data failure inside the cell
                        if isinstance(exc, FileExistsError):
                            raise
                        cell_dir = _cell_output_dir(
                            out_root,
                            availability=avail,
                            mask_seed=eff_mask_seed,
                            imputation=imp_method,
                            model_name=m_name,
                            run_seed=r_seed,
                        )
                        failed_path = cell_dir / "run_manifest.json"
                        if failed_path.exists() and json.loads(failed_path.read_text(encoding="utf-8")).get("status") == "failed":
                            any_cell_failed = True
                            cell_manifests.append(
                                json.loads(failed_path.read_text(encoding="utf-8"))
                            )
                            if fail_fast:
                                raise
                        else:
                            # Conflict/corruption detected prior to training -> raise loudly
                            raise
                    except Exception as exc:
                        any_cell_failed = True
                        cell_dir = _cell_output_dir(
                            out_root,
                            availability=avail,
                            mask_seed=eff_mask_seed,
                            imputation=imp_method,
                            model_name=m_name,
                            run_seed=r_seed,
                        )
                        failed_path = cell_dir / "run_manifest.json"
                        if failed_path.exists():
                            cell_manifests.append(
                                json.loads(failed_path.read_text(encoding="utf-8"))
                            )
                        else:
                            cell_manifests.append(
                                {
                                    "cell_id": _format_cell_id(
                                        availability=avail,
                                        mask_seed=eff_mask_seed,
                                        imputation=imp_method,
                                        model_name=m_name,
                                        run_seed=r_seed,
                                    ),
                                    "model": m_name,
                                    "imputation": imp_method,
                                    "availability": float(avail),
                                    "mask_seed": int(eff_mask_seed),
                                    "run_seed": int(r_seed),
                                    "status": "failed",
                                    "error_type": type(exc).__name__,
                                    "error_message": str(exc),
                                }
                            )
                        if fail_fast:
                            raise

            if len(X) == 0:
                if any_cell_failed:
                    keys_verified = False
                    key_status = "failed_or_incomplete"
                else:
                    keys_verified = True
                    key_status = "skipped_no_sequences"
            elif any_cell_failed or len(cond_pred_keys) != expected_cells_per_condition:
                keys_verified = False
                key_status = "failed_or_incomplete"
            else:
                key_list = list(cond_pred_keys.values())
                ref = key_list[0]
                for other in key_list[1:]:
                    if not _keys_equal(ref, other):
                        raise AssertionError(
                            f"Target key mismatch across models for avail={avail}, imp={imp_method}."
                        )
                keys_verified = True
                key_status = "verified"

            condition_consistency.append(
                {
                    "availability": avail,
                    "mask_seed": eff_mask_seed,
                    "imputation": imp_method,
                    "sequence_count": int(len(X)),
                    "split_counts": _build_split_counts(splits),
                    "split_boundaries": split_audit["boundaries"],
                    "evaluation_coverage_status": cov_summary["evaluation_coverage_status"],
                    "network_coverage_summary": cov_summary,
                    "per_sensor_diagnostics": sensor_diagnostics["per_sensor_diagnostics"],
                    "keys_verified_identical": keys_verified,
                    "key_verification_status": key_status,
                    "verified_model_seed_count": len(cond_pred_keys),
                    "expected_model_seed_count": expected_cells_per_condition,
                    "strict_leakage_free": leakage_audit["strict_leakage_free"],
                    "unresolved_risks": leakage_audit["unresolved_risks"],
                }
            )

    status_counts: dict[str, int] = {}
    for cm in cell_manifests:
        st = str(cm.get("status", "unknown"))
        status_counts[st] = status_counts.get(st, 0) + 1

    all_risks = sorted(
        {
            risk
            for cond in condition_consistency
            for risk in cond["unresolved_risks"]
        }
    )
    assumptions = _build_reproduction_assumptions(
        config=eff_cfg,
        model_names=model_list,
        mask_seed=eff_mask_seed,
        run_seeds=seed_list,
        kriging_mode=eff_kriging_mode,
        leakage_risks=all_risks,
        adapter_provenance=adapter_provenance,
    )

    index_payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(dataset_path),
        "dataset_path_resolved": str(Path(dataset_path).resolve()),
        "is_synthetic": bool(synthetic_flag),
        "data_adapter": adapter_provenance,
        "purpose": (
            "SYNTHETIC SOFTWARE-TESTING ONLY (not research results)."
            if synthetic_flag
            else "Member 4 DL experiment matrix outputs (subject to documented reproduction assumptions)."
        ),
        "output_dir": str(out_root),
        "mask_seed": eff_mask_seed,
        "run_seeds": seed_list,
        "seed_provenance": {
            "mask_seed": eff_mask_seed,
            "mask_seed_source": mask_seed_source,
            "run_seeds": seed_list,
            "run_seed_source": run_seed_source,
        },
        "availabilities": avail_list,
        "imputations": imp_list,
        "models": model_list,
        "kriging_variogram_mode": eff_kriging_mode,
        "require_full_sensor_coverage": eff_require_full_coverage,
        "strict_leakage_free": (
            len(all_risks) == 0
            and all(bool(c["strict_leakage_free"]) for c in condition_consistency)
        ),
        "unresolved_leakage_risks": all_risks,
        "reproduction_assumptions": assumptions,
        "total_cells": len(cell_manifests),
        "status_counts": status_counts,
        "sensor_coverage_summary": _summarize_matrix_sensor_coverage(condition_consistency),
        "condition_consistency": condition_consistency,
        "elapsed_seconds": round(time.perf_counter() - matrix_started, 4),
        "software_versions": _software_versions(),
        "cells": cell_manifests,
    }
    if write_index:
        if resume and index_path.exists() and not overwrite:
            index_payload = _merge_experiment_index(
                index_path=index_path,
                new_payload=index_payload,
            )
        _write_json_file(index_path, index_payload)
    return index_payload
