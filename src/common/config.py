"""Centralized configuration loading and validation utilities."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
import yaml


class ConfigError(ValueError):
    """Raised when configuration files are missing, malformed, or inconsistent."""


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping from disk with explicit validation."""
    resolved = Path(path)
    if not resolved.exists():
        raise ConfigError(f"Configuration file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)

    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ConfigError(
            f"Configuration file must contain a top-level mapping: {resolved}"
        )
    return loaded


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two dictionaries without mutating the inputs."""
    merged = deepcopy(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _validate_timezone(tz_name: Any, context: str) -> None:
    """Validate that a timezone setting is a non-empty, recognized IANA/UTC name."""
    if not isinstance(tz_name, str) or not tz_name.strip():
        raise ConfigError(f"{context} must be a non-empty timezone string.")
    if tz_name.upper() == "UTC":
        return
    try:
        ZoneInfo(tz_name)
    except ZoneInfoNotFoundError as exc:
        raise ConfigError(f"Unrecognized timezone '{tz_name}' in {context}.") from exc


def _validate_string_id_list(ids: Any, context: str) -> list[str]:
    """Ensure identifier lists contain non-empty strings (never coerced ints)."""
    if not isinstance(ids, list) or not ids:
        raise ConfigError(f"{context} must be a non-empty list of string IDs.")
    cleaned: list[str] = []
    for item in ids:
        if not isinstance(item, str) or not item.strip():
            raise ConfigError(
                f"All entries in {context} must be non-empty strings; got {item!r}."
            )
        cleaned.append(item)
    if len(set(cleaned)) != len(cleaned):
        raise ConfigError(f"Duplicate identifiers found in {context}.")
    return cleaned


def validate_data_config(config: dict[str, Any]) -> None:
    """Validate the centralized data configuration block."""
    if "data" not in config or not isinstance(config["data"], dict):
        raise ConfigError("Configuration must define a 'data' mapping.")

    data_cfg = config["data"]
    required_keys = (
        "start",
        "end_exclusive",
        "frequency",
        "timezone",
        "sensor_ids",
        "sensor_aqms_mapping",
    )
    missing = [key for key in required_keys if key not in data_cfg]
    if missing:
        raise ConfigError(f"Missing required data config keys: {missing}")

    _validate_timezone(data_cfg["timezone"], "data.timezone")

    try:
        start_ts = pd.Timestamp(data_cfg["start"])
        end_ts = pd.Timestamp(data_cfg["end_exclusive"])
    except Exception as exc:
        raise ConfigError(
            "data.start and data.end_exclusive must be valid ISO-8601 timestamps."
        ) from exc

    if start_ts >= end_ts:
        raise ConfigError(
            f"data.start ({start_ts}) must be strictly before data.end_exclusive ({end_ts})."
        )

    if not isinstance(data_cfg["frequency"], str) or not data_cfg["frequency"].strip():
        raise ConfigError("data.frequency must be a non-empty frequency string (e.g. '1h').")

    sensor_ids = _validate_string_id_list(data_cfg["sensor_ids"], "data.sensor_ids")

    mapping = data_cfg["sensor_aqms_mapping"]
    if not isinstance(mapping, dict):
        raise ConfigError("data.sensor_aqms_mapping must be a mapping.")

    for sensor_id in sensor_ids:
        if sensor_id not in mapping:
            raise ConfigError(
                f"Sensor ID '{sensor_id}' in data.sensor_ids is missing from data.sensor_aqms_mapping."
            )
        entry = mapping[sensor_id]
        if not isinstance(entry, dict) or not isinstance(entry.get("aqms_id"), str) or not entry["aqms_id"].strip():
            raise ConfigError(
                f"Mapping for sensor '{sensor_id}' must include a non-empty string 'aqms_id'."
            )

    if "synthetic" in data_cfg:
        _validate_synthetic_config(data_cfg["synthetic"])


def _validate_synthetic_config(syn_cfg: Any) -> None:
    """Validate the synthetic integration dataset configuration block."""
    if not isinstance(syn_cfg, dict):
        raise ConfigError("data.synthetic must be a mapping.")

    if not syn_cfg.get("is_synthetic", False):
        raise ConfigError("data.synthetic.is_synthetic must be explicitly set to true.")

    _validate_timezone(syn_cfg.get("timezone"), "data.synthetic.timezone")

    days = syn_cfg.get("days")
    if not isinstance(days, int) or days <= 0:
        raise ConfigError("data.synthetic.days must be a positive integer.")

    sensor_ids = _validate_string_id_list(
        syn_cfg.get("sensor_ids"), "data.synthetic.sensor_ids"
    )
    sensors = syn_cfg.get("sensors")
    if not isinstance(sensors, dict):
        raise ConfigError("data.synthetic.sensors must be a mapping.")

    required_sensor_fields = (
        "aqms_id",
        "latitude",
        "longitude",
        "altitude_m",
        "pm25_baseline",
        "diurnal_amp",
        "noise_std",
    )
    for sensor_id in sensor_ids:
        if sensor_id not in sensors or not isinstance(sensors[sensor_id], dict):
            raise ConfigError(
                f"Synthetic sensor '{sensor_id}' is missing metadata in data.synthetic.sensors."
            )
        missing_fields = [
            f for f in required_sensor_fields if f not in sensors[sensor_id]
        ]
        if missing_fields:
            raise ConfigError(
                f"Synthetic sensor '{sensor_id}' is missing fields: {missing_fields}"
            )
        aqms_id = sensors[sensor_id]["aqms_id"]
        if not isinstance(aqms_id, str) or not aqms_id.strip():
            raise ConfigError(
                f"Synthetic sensor '{sensor_id}' must have a non-empty string aqms_id."
            )


def load_config(
    data_config_path: str | Path | None = None,
    base_config_path: str | Path | None = None,
    missingness_config_path: str | Path | None = None,
    models_config_path: str | Path | None = None,
    experiments_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load and merge base, data, and optional missingness/models/experiments YAML configs."""
    root = get_project_root()
    resolved_base = (
        Path(base_config_path)
        if base_config_path is not None
        else root / "configs" / "base.yaml"
    )
    resolved_data = (
        Path(data_config_path)
        if data_config_path is not None
        else root / "configs" / "data.yaml"
    )
    resolved_miss = (
        Path(missingness_config_path)
        if missingness_config_path is not None
        else root / "configs" / "missingness.yaml"
    )
    resolved_models = (
        Path(models_config_path)
        if models_config_path is not None
        else root / "configs" / "models.yaml"
    )
    resolved_exps = (
        Path(experiments_config_path)
        if experiments_config_path is not None
        else root / "configs" / "experiments.yaml"
    )

    base_cfg = load_yaml(resolved_base)
    data_cfg = load_yaml(resolved_data)
    merged = _deep_merge(base_cfg, data_cfg)
    for optional_path in (resolved_miss, resolved_models, resolved_exps):
        if optional_path.exists():
            merged = _deep_merge(merged, load_yaml(optional_path))
    validate_data_config(merged)
    return merged


def build_study_time_index(data_cfg: dict[str, Any]) -> pd.DatetimeIndex:
    """Build the expected hourly DatetimeIndex from start (inclusive) to end_exclusive."""
    timezone = data_cfg["timezone"]
    start_ts = pd.Timestamp(data_cfg["start"])
    end_ts = pd.Timestamp(data_cfg["end_exclusive"])

    if start_ts.tzinfo is None:
        start_ts = start_ts.tz_localize(timezone)
    else:
        start_ts = start_ts.tz_convert(timezone)

    if end_ts.tzinfo is None:
        end_ts = end_ts.tz_localize(timezone)
    else:
        end_ts = end_ts.tz_convert(timezone)

    return pd.date_range(
        start=start_ts,
        end=end_ts,
        freq=data_cfg["frequency"],
        inclusive="left",
    )
