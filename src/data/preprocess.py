"""PurpleAir-AQMS alignment and wide canonical dataset construction (Member 1).

Reads unmodified raw PurpleAir (metadata + 40 full chunks) and raw AQMS (7 full
station-ID segments), aligns them onto the complete 17,544-hour UTC spine for
all 8 sensors (140,352 total rows), converts units (km/hr -> m/s, ft -> m),
resolves the 2024 AQMS station-ID handoff by timestamp, and outputs:
  - Wide master dataset (retaining all 4 PM2.5 A/B channel fields independently)
  - Sensor metadata & AQMS mapping table
  - AQMS station handoff provenance table
  - Preprocessing manifest & data-quality report

Never overwrites raw data, never imputes missing values, and never silently
averages A/B channels or picks an unconfirmed PM2.5 variant.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import build_study_time_index, get_project_root, load_config
from src.data.download_aqms import parse_aqms_csv
from src.data.download_purpleair import (
    parse_purpleair_history_json,
    parse_purpleair_metadata,
)


FEET_TO_METERS = 0.3048

WIDE_PM25_CHANNEL_COLUMNS: dict[str, str] = {
    "pm2.5_atm_a": "pm25_atm_a",
    "pm2.5_atm_b": "pm25_atm_b",
    "pm2.5_cf_1_a": "pm25_cf_1_a",
    "pm2.5_cf_1_b": "pm25_cf_1_b",
}

WIDE_PM25_OBSERVED_COLUMNS: tuple[str, ...] = (
    "pm25_atm_a_observed",
    "pm25_atm_b_observed",
    "pm25_cf_1_a_observed",
    "pm25_cf_1_b_observed",
)


class PreprocessingValidationError(ValueError):
    """Raised when the aligned wide dataset violates integrity or join invariants."""


def build_sensor_metadata_table(
    metadata_manifest_path: str | Path,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Build the verified sensor metadata & AQMS mapping table (ft -> m converted)."""
    data_cfg = config["data"]
    mapping = data_cfg["sensor_aqms_mapping"]
    meta_manifest = json.loads(Path(metadata_manifest_path).read_text(encoding="utf-8"))

    rows: list[dict[str, Any]] = []
    for entry in meta_manifest["sensors"]:
        raw_payload = json.loads(Path(entry["raw_file"]).read_text(encoding="utf-8"))
        parsed = parse_purpleair_metadata(raw_payload)
        sid = parsed["sensor_id"]
        map_info = mapping[sid]
        alt_ft = parsed["altitude_ft"]
        alt_m = round(float(alt_ft) * FEET_TO_METERS, 4) if pd.notna(alt_ft) else np.nan
        rows.append(
            {
                "sensor_id": str(sid),
                "sensor_name": str(parsed.get("name") or ""),
                "aqms_id": str(map_info["aqms_id"]),
                "aqms_station_name": str(map_info["aqms_station_name"]),
                "distance_km": float(map_info["distance_km"]),
                "latitude": float(parsed["latitude"]),
                "longitude": float(parsed["longitude"]),
                "altitude_ft": float(alt_ft) if pd.notna(alt_ft) else np.nan,
                "altitude_m": float(alt_m) if pd.notna(alt_m) else np.nan,
                "altitude_original_unit": "feet",
                "model": parsed.get("model"),
                "hardware": parsed.get("hardware"),
                "firmware_version": parsed.get("firmware_version"),
                "location_type": parsed.get("location_type"),
            }
        )

    df = pd.DataFrame(rows)
    df["sensor_id"] = df["sensor_id"].astype("string")
    df["aqms_id"] = df["aqms_id"].astype("string")
    df["sensor_name"] = df["sensor_name"].astype("string")
    return df


def load_aligned_purpleair_channels(
    full_manifest_path: str | Path,
    *,
    sensor_ids: list[str],
    expected_time_index: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load all 40 PurpleAir raw chunks and left-align each sensor to the UTC spine."""
    pa_manifest = json.loads(Path(full_manifest_path).read_text(encoding="utf-8"))
    chunks_by_sensor: dict[str, list[pd.DataFrame]] = {sid: [] for sid in sensor_ids}

    for chunk_entry in pa_manifest["chunks"]:
        if chunk_entry.get("response_status") not in ("OK", "REUSED"):
            raise PreprocessingValidationError(
                f"Cannot preprocess incomplete PurpleAir chunk: {chunk_entry}"
            )
        sid = str(chunk_entry["sensor_id"])
        raw_payload = json.loads(Path(chunk_entry["raw_file"]).read_text(encoding="utf-8"))
        df_chunk = parse_purpleair_history_json(raw_payload, sensor_id=sid, on_duplicate="raise")
        chunks_by_sensor[sid].append(df_chunk)

    spine_df_template = pd.DataFrame({"timestamp": expected_time_index})
    aligned_frames: list[pd.DataFrame] = []
    pa_quality: dict[str, Any] = {}

    for sid in sensor_ids:
        parts = chunks_by_sensor.get(sid, [])
        if not parts:
            raise PreprocessingValidationError(f"No PurpleAir chunks found for sensor '{sid}'.")

        raw_sensor_df = (
            pd.concat(parts, ignore_index=True)
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        if raw_sensor_df["timestamp"].duplicated().any():
            raise PreprocessingValidationError(
                f"Duplicate timestamps found across chunks for sensor '{sid}'."
            )

        # Restrict strictly to canonical UTC window (never silently include out-of-window rows)
        in_window = raw_sensor_df[
            (raw_sensor_df["timestamp"] >= expected_time_index[0])
            & (raw_sensor_df["timestamp"] <= expected_time_index[-1])
        ].copy()

        merged = spine_df_template.merge(in_window, on="timestamp", how="left")
        merged["sensor_id"] = pd.Series([sid] * len(merged), dtype="string")
        merged["pa_record_present"] = merged["raw_time_stamp"].notna().astype(bool)

        for src_col, dst_col in WIDE_PM25_CHANNEL_COLUMNS.items():
            merged[dst_col] = pd.to_numeric(merged[src_col], errors="coerce").astype("float64")
            merged[f"{dst_col}_observed"] = merged[dst_col].notna().astype(bool)

        merged["pm25_atm_ab_diff"] = (merged["pm25_atm_a"] - merged["pm25_atm_b"]).astype("float64")
        merged["pm25_cf_1_ab_diff"] = (merged["pm25_cf_1_a"] - merged["pm25_cf_1_b"]).astype("float64")

        absent_hours = int((~merged["pa_record_present"]).sum())
        intra_row_nulls = {
            dst_col: int((merged["pa_record_present"] & merged[dst_col].isna()).sum())
            for dst_col in WIDE_PM25_CHANNEL_COLUMNS.values()
        }
        total_missing_hours = {
            dst_col: int(merged[dst_col].isna().sum())
            for dst_col in WIDE_PM25_CHANNEL_COLUMNS.values()
        }

        pa_quality[sid] = {
            "expected_hours": int(len(expected_time_index)),
            "returned_records": int(merged["pa_record_present"].sum()),
            "absent_hours": absent_hours,
            "coverage_pct": round(float(merged["pa_record_present"].mean() * 100.0), 3),
            "nulls_within_returned_records": intra_row_nulls,
            "total_missing_hours_per_channel": total_missing_hours,
            "atm_ab_abs_diff_mean": round(float(merged["pm25_atm_ab_diff"].abs().mean()), 4),
            "atm_ab_abs_diff_max": round(float(merged["pm25_atm_ab_diff"].abs().max()), 4),
            "cf1_ab_abs_diff_mean": round(float(merged["pm25_cf_1_ab_diff"].abs().mean()), 4),
            "cf1_ab_abs_diff_max": round(float(merged["pm25_cf_1_ab_diff"].abs().max()), 4),
        }

        keep_cols = [
            "timestamp",
            "sensor_id",
            "pm25_atm_a",
            "pm25_atm_b",
            "pm25_cf_1_a",
            "pm25_cf_1_b",
            "pm25_atm_a_observed",
            "pm25_atm_b_observed",
            "pm25_cf_1_a_observed",
            "pm25_cf_1_b_observed",
            "pm25_atm_ab_diff",
            "pm25_cf_1_ab_diff",
        ]
        aligned_frames.append(merged[keep_cols])

    combined_pa = pd.concat(aligned_frames, ignore_index=True)
    return combined_pa, pa_quality


def load_aligned_aqms_meteorology(
    aqms_manifest_path: str | Path,
    *,
    expected_time_index: pd.DatetimeIndex,
    target_timezone: str = "UTC",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load all 7 AQMS raw CSVs, resolve historical handoffs, and align to UTC spine."""
    aq_manifest = json.loads(Path(aqms_manifest_path).read_text(encoding="utf-8"))
    segments = aq_manifest.get("segments") or []

    frames_by_canonical: dict[str, list[pd.DataFrame]] = {}
    handoff_rows: list[dict[str, Any]] = []

    for entry in segments:
        if entry.get("response_status") != "OK":
            raise PreprocessingValidationError(f"Incomplete AQMS segment in manifest: {entry}")
        canonical_id = str(entry["canonical_aqms_id"])
        raw_text = Path(entry["raw_file"]).read_text(encoding="utf-8", errors="replace")
        df_seg, meta = parse_aqms_csv(
            raw_text,
            canonical_aqms_id=canonical_id,
            target_timezone=target_timezone,
            on_duplicate="raise",
        )
        # Filter strictly to canonical UTC study window before combining segments
        in_window = df_seg[
            (df_seg["timestamp"] >= expected_time_index[0])
            & (df_seg["timestamp"] <= expected_time_index[-1])
        ].copy()
        frames_by_canonical.setdefault(canonical_id, []).append(in_window)

        handoff_rows.append(
            {
                "canonical_aqms_id": canonical_id,
                "source_station_id": str(entry["source_station_id"]),
                "station_name": str(entry["station_name"]),
                "area_operator_name": str(entry["area_operator_name"]),
                "query_start_mst": str(entry["query_start_date"]),
                "query_end_mst": str(entry["query_end_date"]),
                "in_window_rows": int(len(in_window)),
                "effective_start_utc": in_window["timestamp"].min().isoformat() if not in_window.empty else None,
                "effective_end_utc": in_window["timestamp"].max().isoformat() if not in_window.empty else None,
                "station_latitude": meta["station_latitude"],
                "station_longitude": meta["station_longitude"],
            }
        )

    aqms_aligned_frames: list[pd.DataFrame] = []
    aqms_quality: dict[str, Any] = {}
    spine_df = pd.DataFrame({"timestamp": expected_time_index})

    for canonical_id, seg_frames in sorted(frames_by_canonical.items()):
        combined = pd.concat(seg_frames, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
        if combined["timestamp"].duplicated().any():
            raise PreprocessingValidationError(
                f"Ambiguous/duplicate timestamp across handoff for canonical AQMS '{canonical_id}'."
            )

        aligned = spine_df.merge(combined, on="timestamp", how="left")
        if aligned["source_station_id"].isna().any():
            missing_n = int(aligned["source_station_id"].isna().sum())
            raise PreprocessingValidationError(
                f"AQMS '{canonical_id}' has {missing_n} unmatched hours on the canonical UTC spine."
            )

        aligned["aqms_id"] = pd.Series([canonical_id] * len(aligned), dtype="string")
        aligned["aqms_source_station_id"] = aligned["source_station_id"].astype("string")

        met_cols = ["temperature_c", "relative_humidity_pct", "wind_speed_mps", "wind_direction_deg"]
        for col in met_cols:
            aligned[col] = pd.to_numeric(aligned[col], errors="coerce").astype("float64")

        aqms_quality[canonical_id] = {
            "expected_hours": int(len(expected_time_index)),
            "matched_hours": int(len(aligned)),
            "missing_counts": {c: int(aligned[c].isna().sum()) for c in met_cols},
            "missing_pct": {c: round(float(aligned[c].isna().mean() * 100.0), 3) for c in met_cols},
        }

        keep_cols = [
            "timestamp",
            "aqms_id",
            "aqms_source_station_id",
            "temperature_c",
            "relative_humidity_pct",
            "wind_speed_mps",
            "wind_direction_deg",
            "temp_flag",
            "rh_flag",
            "wsp_flag",
            "wdr_flag",
        ]
        # Rename flags clearly as aqms_*_flag
        renamed = aligned[keep_cols].rename(
            columns={
                "temp_flag": "aqms_temp_flag",
                "rh_flag": "aqms_rh_flag",
                "wsp_flag": "aqms_wsp_flag",
                "wdr_flag": "aqms_wdr_flag",
            }
        )
        aqms_aligned_frames.append(renamed)

    aqms_all = pd.concat(aqms_aligned_frames, ignore_index=True)
    handoff_df = pd.DataFrame(handoff_rows)
    handoff_df["canonical_aqms_id"] = handoff_df["canonical_aqms_id"].astype("string")
    handoff_df["source_station_id"] = handoff_df["source_station_id"].astype("string")
    return aqms_all, handoff_df, aqms_quality


def validate_wide_dataset(
    df: pd.DataFrame,
    *,
    expected_sensor_ids: list[str],
    expected_time_index: pd.DatetimeIndex,
) -> None:
    """Strictly validate the aligned 140,352-row wide PurpleAir-AQMS dataset."""
    expected_rows = len(expected_sensor_ids) * len(expected_time_index)
    if len(df) != expected_rows:
        raise PreprocessingValidationError(
            f"Expected {expected_rows} rows, got {len(df)}."
        )

    if df.duplicated(subset=["sensor_id", "timestamp"]).any():
        raise PreprocessingValidationError("Duplicate (sensor_id, timestamp) pairs found.")

    if set(df["sensor_id"].unique()) != set(expected_sensor_ids):
        raise PreprocessingValidationError("Sensor IDs do not match configured 8 sensors.")

    counts = df.groupby("sensor_id")["timestamp"].count()
    if not (counts == len(expected_time_index)).all():
        raise PreprocessingValidationError("Not all sensors have 17,544 hourly timestamps.")

    if (df["timestamp"] < expected_time_index[0]).any() or (df["timestamp"] > expected_time_index[-1]).any():
        raise PreprocessingValidationError("Timestamps found outside canonical study period.")

    for src_col in WIDE_PM25_CHANNEL_COLUMNS.values():
        obs_col = f"{src_col}_observed"
        if not pd.api.types.is_bool_dtype(df[obs_col]):
            raise PreprocessingValidationError(f"Column '{obs_col}' must be boolean.")
        if (df[obs_col] & df[src_col].isna()).any() or ((~df[obs_col]) & df[src_col].notna()).any():
            raise PreprocessingValidationError(
                f"Inconsistency between '{src_col}' and '{obs_col}'."
            )

    if (df["wind_speed_mps"].dropna() < 0).any():
        raise PreprocessingValidationError("Negative wind_speed_mps values found.")
    wdr = df["wind_direction_deg"].dropna()
    if ((wdr < 0) | (wdr > 360)).any():
        raise PreprocessingValidationError("wind_direction_deg outside [0, 360].")


def run_preprocessing(
    config: dict[str, Any] | None = None,
    *,
    purpleair_full_manifest: str | Path | None = None,
    purpleair_metadata_manifest: str | Path | None = None,
    aqms_full_manifest: str | Path | None = None,
    output_wide_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute full PurpleAir-AQMS alignment and write all processed/interim deliverables."""
    cfg = config if config is not None else load_config()
    root = get_project_root()
    data_cfg = cfg["data"]
    paths_cfg = cfg["paths"]

    pa_full_manifest = (
        Path(purpleair_full_manifest)
        if purpleair_full_manifest is not None
        else root / data_cfg["purpleair_source"]["full_dir"] / "manifest.json"
    )
    pa_meta_manifest = (
        Path(purpleair_metadata_manifest)
        if purpleair_metadata_manifest is not None
        else root / data_cfg["purpleair_source"]["metadata_dir"] / "manifest.json"
    )
    aq_full_manifest = (
        Path(aqms_full_manifest)
        if aqms_full_manifest is not None
        else root / data_cfg["aqms_source"]["full_dir"] / "manifest.json"
    )

    sensor_ids = [str(s) for s in data_cfg["sensor_ids"]]
    expected_time_index = build_study_time_index(data_cfg)
    target_tz = str(data_cfg["timezone"])

    # 1. Build sensor metadata & mapping table
    sensor_meta_df = build_sensor_metadata_table(pa_meta_manifest, cfg)

    # 2. Align PurpleAir 4-channel PM2.5 observations onto 17,544-hour UTC spine
    pa_aligned_df, pa_quality = load_aligned_purpleair_channels(
        pa_full_manifest,
        sensor_ids=sensor_ids,
        expected_time_index=expected_time_index,
    )

    # 3. Align AQMS meteorology (resolving 2024-03-01 station-ID handoffs by timestamp)
    aqms_aligned_df, handoff_df, aqms_quality = load_aligned_aqms_meteorology(
        aq_full_manifest,
        expected_time_index=expected_time_index,
        target_timezone=target_tz,
    )

    # 4. Join sensor metadata (gives aqms_id, latitude, longitude, altitude_m, sensor_name)
    meta_join_cols = [
        "sensor_id",
        "sensor_name",
        "aqms_id",
        "latitude",
        "longitude",
        "altitude_m",
    ]
    wide_df = pa_aligned_df.merge(
        sensor_meta_df[meta_join_cols],
        on="sensor_id",
        how="left",
        validate="many_to_one",
    )

    # 5. Join AQMS meteorology on (aqms_id, timestamp)
    wide_df = wide_df.merge(
        aqms_aligned_df,
        on=["aqms_id", "timestamp"],
        how="left",
        validate="many_to_one",
    )

    # Enforce deterministic column order and sorting
    ordered_cols = [
        "timestamp",
        "sensor_id",
        "sensor_name",
        "aqms_id",
        "aqms_source_station_id",
        "pm25_atm_a",
        "pm25_atm_b",
        "pm25_cf_1_a",
        "pm25_cf_1_b",
        "pm25_atm_a_observed",
        "pm25_atm_b_observed",
        "pm25_cf_1_a_observed",
        "pm25_cf_1_b_observed",
        "pm25_atm_ab_diff",
        "pm25_cf_1_ab_diff",
        "temperature_c",
        "relative_humidity_pct",
        "wind_speed_mps",
        "wind_direction_deg",
        "aqms_temp_flag",
        "aqms_rh_flag",
        "aqms_wsp_flag",
        "aqms_wdr_flag",
        "latitude",
        "longitude",
        "altitude_m",
    ]
    wide_df = (
        wide_df[ordered_cols]
        .sort_values(["sensor_id", "timestamp"])
        .reset_index(drop=True)
    )

    validate_wide_dataset(
        wide_df,
        expected_sensor_ids=sensor_ids,
        expected_time_index=expected_time_index,
    )

    # 6. Write outputs under interim/ and processed/
    interim_dir = root / paths_cfg["interim_dir"]
    processed_dir = root / paths_cfg["processed_dir"]
    interim_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    wide_csv_path = (
        Path(output_wide_path)
        if output_wide_path is not None
        else processed_dir / "edmonton_pm25_aqms_2023_2024_wide.csv"
    )
    sensor_meta_path = interim_dir / "sensor_metadata_table.csv"
    handoff_path = interim_dir / "aqms_handoff_mapping.csv"
    manifest_out_path = processed_dir / "preprocessing_manifest.json"
    quality_out_path = processed_dir / "data_quality_report.json"

    wide_df.to_csv(wide_csv_path, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
    sensor_meta_df.to_csv(sensor_meta_path, index=False)
    handoff_df.to_csv(handoff_path, index=False)

    # Per-sensor combined quality report (PA + joined AQMS missingness)
    per_sensor_report: dict[str, Any] = {}
    for sid, group in wide_df.groupby("sensor_id", sort=True):
        sid_str = str(sid)
        aqms_id = str(group["aqms_id"].iloc[0])
        per_sensor_report[sid_str] = {
            "aqms_id": aqms_id,
            "purpleair": pa_quality[sid_str],
            "aqms_joined_missing_counts": {
                col: int(group[col].isna().sum())
                for col in ["temperature_c", "relative_humidity_pct", "wind_speed_mps", "wind_direction_deg"]
            },
            "aqms_joined_missing_pct": {
                col: round(float(group[col].isna().mean() * 100.0), 3)
                for col in ["temperature_c", "relative_humidity_pct", "wind_speed_mps", "wind_direction_deg"]
            },
        }

    quality_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_rows": int(len(wide_df)),
        "expected_rows": int(len(sensor_ids) * len(expected_time_index)),
        "sensors": len(sensor_ids),
        "hours_per_sensor": int(len(expected_time_index)),
        "failed_or_ambiguous_joins": 0,
        "per_sensor": per_sensor_report,
        "per_aqms_station": aqms_quality,
    }
    quality_out_path.write_text(json.dumps(quality_report, indent=2), encoding="utf-8")

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "study_period_utc": {
            "start": str(data_cfg["start"]),
            "end_exclusive": str(data_cfg["end_exclusive"]),
            "frequency": str(data_cfg["frequency"]),
            "canonical_timezone": target_tz,
            "timezone_is_provisional": bool(data_cfg.get("timezone_is_provisional", True)),
        },
        "pm25_variant_status": (
            "UNRESOLVED: Retained all 4 raw channel series (pm25_atm_a, pm25_atm_b, "
            "pm25_cf_1_a, pm25_cf_1_b) and A/B differences without averaging or selecting "
            "a single paper variant."
        ),
        "transformations": {
            "aqms_timestamp_source": "Fixed MST (UTC-7, no DST) converted to UTC",
            "aqms_wind_speed": "km/hr divided by 3.6 -> wind_speed_mps",
            "purpleair_altitude": "feet multiplied by 0.3048 -> altitude_m",
            "aqms_handoff_resolution": "Pre-2024-03-01 MST (1530, 1029, 1671) and post-2024-03-01 MST (1722, 1726, 1724) joined by timestamp",
        },
        "inputs": {
            "purpleair_full_manifest": str(pa_full_manifest),
            "purpleair_metadata_manifest": str(pa_meta_manifest),
            "aqms_full_manifest": str(aq_full_manifest),
        },
        "outputs": {
            "wide_dataset_csv": str(wide_csv_path),
            "sensor_metadata_table_csv": str(sensor_meta_path),
            "aqms_handoff_mapping_csv": str(handoff_path),
            "data_quality_report_json": str(quality_out_path),
        },
        "row_count": int(len(wide_df)),
        "columns": list(wide_df.columns),
    }
    manifest_out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "wide_csv": wide_csv_path,
        "sensor_metadata_csv": sensor_meta_path,
        "aqms_handoff_csv": handoff_path,
        "manifest_json": manifest_out_path,
        "quality_report_json": quality_out_path,
        "row_count": len(wide_df),
    }
