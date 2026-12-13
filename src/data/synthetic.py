"""Reproducible synthetic integration dataset generator.

NOTE: Data produced by this module is EXCLUSIVELY for software testing and
cross-member pipeline integration. Never represent synthetic data as actual
research results from Chowdhury et al. (2026).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import ConfigError, load_config
from src.common.schema import (
    CANONICAL_COLUMNS,
    cast_to_canonical_dtypes,
    validate_processed_data,
)


def _generate_station_meteorology(
    timestamps: pd.DatetimeIndex,
    aqms_ids: list[str],
    rng: np.random.Generator,
    met_missing_rate: float,
) -> dict[str, pd.DataFrame]:
    """Generate correlated, plausible hourly meteorology per synthetic AQMS station."""
    n_hours = len(timestamps)
    hours = np.arange(n_hours, dtype=np.float64)
    hour_of_day = timestamps.hour.to_numpy(dtype=np.float64)

    # Regional synoptic weather wave (multi-day temperature/pressure oscillation)
    regional_temp_wave = (
        -6.0
        + 7.0 * np.sin(2.0 * np.pi * hours / (24.0 * 14.0) - 0.8)
        + 4.5 * np.sin(2.0 * np.pi * hours / (24.0 * 90.0) - 1.1)
    )
    regional_wind_base = 3.4 + 1.5 * np.sin(2.0 * np.pi * hours / (24.0 * 5.0))
    base_wind_dir = (245.0 + 40.0 * np.sin(2.0 * np.pi * hours / (24.0 * 7.0))) % 360.0

    station_frames: dict[str, pd.DataFrame] = {}
    for idx, aqms_id in enumerate(sorted(set(aqms_ids))):
        station_temp_offset = (idx - 1.5) * 0.4
        diurnal_temp = 4.2 * np.sin(2.0 * np.pi * (hour_of_day - 9.0) / 24.0)
        temp_c = (
            regional_temp_wave
            + station_temp_offset
            + diurnal_temp
            + rng.normal(0.0, 1.1, size=n_hours)
        )

        # Relative humidity inversely related to diurnal warming
        rh_pct = np.clip(
            68.0
            - 1.1 * diurnal_temp
            - 0.35 * (temp_c + 6.0)
            + rng.normal(0.0, 5.0, size=n_hours),
            12.0,
            99.0,
        )

        wind_speed_mps = np.clip(
            regional_wind_base + rng.normal(0.0, 1.0, size=n_hours),
            0.2,
            16.0,
        )
        wind_dir_deg = (
            base_wind_dir + rng.normal(0.0, 18.0, size=n_hours)
        ) % 360.0

        met_df = pd.DataFrame(
            {
                "temperature_c": np.round(temp_c, 2),
                "relative_humidity_pct": np.round(rh_pct, 2),
                "wind_speed_mps": np.round(wind_speed_mps, 2),
                "wind_direction_deg": np.round(wind_dir_deg, 1),
            }
        )

        if met_missing_rate > 0.0:
            for col in met_df.columns:
                missing_mask = rng.random(n_hours) < met_missing_rate
                met_df.loc[missing_mask, col] = np.nan

        station_frames[aqms_id] = met_df

    return station_frames


def _generate_ar1_noise(n_steps: int, phi: float, std: float, rng: np.random.Generator) -> np.ndarray:
    """Generate zero-mean AR(1) autocorrelated noise for realistic hourly dynamics."""
    innovations = rng.normal(0.0, std * np.sqrt(1.0 - phi**2), size=n_steps)
    series = np.empty(n_steps, dtype=np.float64)
    series[0] = rng.normal(0.0, std)
    for t in range(1, n_steps):
        series[t] = phi * series[t - 1] + innovations[t]
    return series


def _inject_pm25_missingness(
    n_hours: int,
    rng: np.random.Generator,
    point_missing_rate: float,
    gap_count: int,
    gap_min_hours: int,
    gap_max_hours: int,
) -> np.ndarray:
    """Return a boolean observation mask (True = observed, False = missing)."""
    observed = rng.random(n_hours) >= point_missing_rate

    if gap_count > 0 and n_hours > gap_max_hours:
        max_start = n_hours - gap_max_hours
        for _ in range(gap_count):
            start_idx = int(rng.integers(0, max_start))
            gap_len = int(rng.integers(gap_min_hours, gap_max_hours + 1))
            observed[start_idx : start_idx + gap_len] = False

    # Guarantee at least one missing and one observed value for interface testing
    if observed.all():
        observed[int(rng.integers(0, n_hours))] = False
    if not observed.any():
        observed[int(rng.integers(0, n_hours))] = True

    return observed


def generate_synthetic_dataset(
    config: dict[str, Any] | None = None,
    *,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate the canonical 90-day synthetic integration dataset (17,280 rows).

    Parameters
    ----------
    config:
        Merged project configuration dictionary. Loaded from configs/ if omitted.
    seed:
        Optional random seed override. Defaults to data.synthetic.seed in config.
    """
    cfg = config if config is not None else load_config()
    syn_cfg = cfg.get("data", {}).get("synthetic")
    if not isinstance(syn_cfg, dict) or not syn_cfg.get("is_synthetic", False):
        raise ConfigError(
            "Valid 'data.synthetic' configuration with is_synthetic=true is required."
        )

    effective_seed = int(seed if seed is not None else syn_cfg["seed"])
    rng = np.random.default_rng(effective_seed)

    timezone = str(syn_cfg["timezone"])
    start_ts = pd.Timestamp(syn_cfg["start"])
    if start_ts.tzinfo is None:
        start_ts = start_ts.tz_localize(timezone)
    else:
        start_ts = start_ts.tz_convert(timezone)

    days = int(syn_cfg["days"])
    frequency = str(syn_cfg["frequency"])
    n_periods = days * 24
    timestamps = pd.date_range(start=start_ts, periods=n_periods, freq=frequency)

    sensor_ids: list[str] = list(syn_cfg["sensor_ids"])
    sensors_meta: dict[str, dict[str, Any]] = syn_cfg["sensors"]
    aqms_ids = [str(sensors_meta[sid]["aqms_id"]) for sid in sensor_ids]

    station_met = _generate_station_meteorology(
        timestamps=timestamps,
        aqms_ids=aqms_ids,
        rng=rng,
        met_missing_rate=float(syn_cfg.get("met_missing_rate", 0.02)),
    )

    # Shared regional pollution episode signal (e.g. cold stagnant inversion events)
    hours = np.arange(n_periods, dtype=np.float64)
    regional_episode = (
        4.0 * np.exp(-0.5 * ((hours - 480.0) / 36.0) ** 2)
        + 6.5 * np.exp(-0.5 * ((hours - 1350.0) / 48.0) ** 2)
        + 2.0 * np.sin(2.0 * np.pi * hours / (24.0 * 11.0))
    )
    hour_of_day = timestamps.hour.to_numpy(dtype=np.float64)

    sensor_frames: list[pd.DataFrame] = []
    for sensor_id in sensor_ids:
        meta = sensors_meta[sensor_id]
        aqms_id = str(meta["aqms_id"])
        met_df = station_met[aqms_id]

        baseline = float(meta["pm25_baseline"])
        diurnal_amp = float(meta["diurnal_amp"])
        noise_std = float(meta["noise_std"])

        diurnal_cycle = diurnal_amp * (
            0.6 * np.sin(2.0 * np.pi * (hour_of_day - 7.0) / 24.0)
            + 0.4 * np.sin(2.0 * np.pi * (hour_of_day - 19.0) / 24.0)
        )
        # Higher wind disperses PM2.5 slightly; use station wind speed filled gently only for signal generation
        wind_filled = met_df["wind_speed_mps"].ffill().bfill().to_numpy(dtype=np.float64)
        wind_dispersion = -0.45 * (wind_filled - 3.4)

        ar_noise = _generate_ar1_noise(n_periods, phi=0.72, std=noise_std, rng=rng)
        pm25_values = np.clip(
            baseline + diurnal_cycle + regional_episode + wind_dispersion + ar_noise,
            0.5,
            None,
        )
        pm25_values = np.round(pm25_values, 2)

        observed_mask = _inject_pm25_missingness(
            n_hours=n_periods,
            rng=rng,
            point_missing_rate=float(syn_cfg.get("pm25_point_missing_rate", 0.04)),
            gap_count=int(syn_cfg.get("pm25_gap_count_per_sensor", 3)),
            gap_min_hours=int(syn_cfg.get("pm25_gap_min_hours", 4)),
            gap_max_hours=int(syn_cfg.get("pm25_gap_max_hours", 18)),
        )
        pm25_with_missing = pm25_values.astype(np.float64)
        pm25_with_missing[~observed_mask] = np.nan

        sensor_df = pd.DataFrame(
            {
                "timestamp": timestamps,
                "sensor_id": sensor_id,
                "aqms_id": aqms_id,
                "pm25": pm25_with_missing,
                "temperature_c": met_df["temperature_c"].to_numpy(dtype=np.float64),
                "relative_humidity_pct": met_df["relative_humidity_pct"].to_numpy(dtype=np.float64),
                "wind_speed_mps": met_df["wind_speed_mps"].to_numpy(dtype=np.float64),
                "wind_direction_deg": met_df["wind_direction_deg"].to_numpy(dtype=np.float64),
                "latitude": float(meta["latitude"]),
                "longitude": float(meta["longitude"]),
                "altitude_m": float(meta["altitude_m"]),
                "pm25_observed": observed_mask,
            }
        )
        sensor_frames.append(sensor_df)

    combined = pd.concat(sensor_frames, ignore_index=True)
    combined = combined.sort_values(["sensor_id", "timestamp"]).reset_index(drop=True)
    canonical_df = cast_to_canonical_dtypes(
        combined,
        timezone=timezone,
        columns=CANONICAL_COLUMNS,
    )
    validate_processed_data(canonical_df)
    return canonical_df


def save_synthetic_dataset(
    df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Validate and save the synthetic dataset to CSV with ISO-8601 timestamps."""
    validate_processed_data(df)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(destination, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
    return destination
