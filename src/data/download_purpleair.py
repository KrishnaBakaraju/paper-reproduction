"""PurpleAir API v1 metadata, preflight, and historical hourly downloader.

Official API documentation: https://api.purpleair.com/
Authentication uses the PURPLEAIR_API_KEY environment variable (X-API-Key header).
Never hardcode, print, log, or persist the API key in manifests or outputs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import time
from typing import Any, Iterable

import numpy as np
import pandas as pd
import requests

from src.common.config import ConfigError, get_project_root, load_config


class PurpleAirAuthError(RuntimeError):
    """Raised when PURPLEAIR_API_KEY is missing or rejected by PurpleAir API."""


class PurpleAirDownloadError(RuntimeError):
    """Raised when a PurpleAir API request fails or returns an invalid response."""


class PurpleAirParseError(ValueError):
    """Raised when a PurpleAir JSON payload is malformed or has duplicate timestamps."""


class PurpleAirBudgetError(PurpleAirDownloadError):
    """Raised when a request would exceed the configured --max-points ceiling."""


# Documented per-row point weights: single-channel (_a/_b) = 1 pt/row;
# dual-channel averaged / environmental fields = 2 pts/row (conservative default = 2).
FIELD_POINT_COSTS: dict[str, int] = {
    "pm2.5_atm_a": 1,
    "pm2.5_atm_b": 1,
    "pm2.5_cf_1_a": 1,
    "pm2.5_cf_1_b": 1,
    "pm2.5_alt_a": 1,
    "pm2.5_alt_b": 1,
    "pm2.5_atm": 2,
    "pm2.5_cf_1": 2,
    "pm2.5_alt": 2,
    "humidity": 2,
    "temperature": 2,
}


def estimate_history_request_points(n_rows: int, fields: Iterable[str]) -> int:
    """Estimate PurpleAir /history API points (2 base + per-row field weights)."""
    per_row = sum(FIELD_POINT_COSTS.get(str(f), 2) for f in fields)
    return 2 + max(0, int(n_rows)) * per_row


@dataclass(frozen=True)
class PurpleAirChunk:
    """Half-open UTC time chunk [start_utc, end_exclusive_utc) for /history."""

    start_utc: pd.Timestamp
    end_exclusive_utc: pd.Timestamp

    @property
    def start_epoch(self) -> int:
        return int(self.start_utc.timestamp())

    @property
    def end_epoch(self) -> int:
        return int(self.end_exclusive_utc.timestamp())


def redact_api_key(text: str, api_key: str | None) -> str:
    """Replace any occurrence of api_key in text with '[REDACTED]'."""
    if api_key and api_key.strip():
        return text.replace(api_key.strip(), "[REDACTED]")
    return text


def get_purpleair_api_key(env_var: str = "PURPLEAIR_API_KEY") -> str:
    """Read the PurpleAir API Read Key from environment variables securely."""
    key = os.environ.get(env_var, "").strip()
    if not key:
        raise PurpleAirAuthError(
            f"Missing '{env_var}' environment variable. Set it in your shell "
            f"(e.g., `$env:{env_var}='...'` in PowerShell) or in a Git-ignored `.env` file "
            "before running live PurpleAir requests."
        )
    return key


def compute_purpleair_chunks(
    start_iso: str,
    end_exclusive_iso: str,
    *,
    max_days: int = 180,
) -> list[PurpleAirChunk]:
    """Split [start, end_exclusive) UTC into contiguous chunks <= max_days each."""
    if max_days <= 0:
        raise ValueError(f"max_days must be positive, got {max_days}.")

    start_ts = pd.Timestamp(start_iso)
    start_ts = start_ts.tz_localize("UTC") if start_ts.tzinfo is None else start_ts.tz_convert("UTC")
    end_ts = pd.Timestamp(end_exclusive_iso)
    end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")

    if start_ts >= end_ts:
        raise ValueError(f"start ({start_ts}) must be strictly before end_exclusive ({end_ts}).")

    chunks: list[PurpleAirChunk] = []
    cursor = start_ts
    step = pd.Timedelta(days=max_days)
    while cursor < end_ts:
        nxt = min(cursor + step, end_ts)
        chunks.append(PurpleAirChunk(start_utc=cursor, end_exclusive_utc=nxt))
        cursor = nxt
    return chunks


class PurpleAirClient:
    """HTTP client for PurpleAir REST API v1 with retries, rate-limit handling, and key redaction."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.purpleair.com/v1",
        session: requests.Session | None = None,
        timeout_seconds: float = 30.0,
        max_retries: int = 4,
        request_delay_seconds: float = 1.5,
    ) -> None:
        if not api_key or not api_key.strip():
            raise PurpleAirAuthError("PurpleAir API key must be non-empty.")
        self._api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.session = session or requests.Session()
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.request_delay_seconds = request_delay_seconds

    def _get(self, path: str, *, params: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers = {"X-API-Key": self._api_key}
        last_error = ""

        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.session.get(
                    url,
                    headers=headers,
                    params=params,
                    timeout=self.timeout_seconds,
                )
            except requests.RequestException as exc:
                last_error = redact_api_key(str(exc), self._api_key)
                if attempt < self.max_retries:
                    time.sleep(min(2.0**attempt, 16.0))
                    continue
                raise PurpleAirDownloadError(
                    f"Request to {url} failed after {self.max_retries} attempts: {last_error}"
                ) from exc

            if resp.status_code in (401, 403):
                body = redact_api_key(resp.text[:300], self._api_key)
                raise PurpleAirAuthError(
                    f"PurpleAir authentication/authorization failed (HTTP {resp.status_code}): {body}"
                )

            if resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After")
                wait_s = float(retry_after) if retry_after and retry_after.isdigit() else min(2.0**attempt * 2.0, 30.0)
                last_error = f"HTTP 429 rate limited"
                if attempt < self.max_retries:
                    time.sleep(wait_s)
                    continue
                raise PurpleAirDownloadError(
                    f"Rate limited by PurpleAir API after {self.max_retries} attempts on {url}."
                )

            if resp.status_code >= 500:
                last_error = f"HTTP {resp.status_code}: {redact_api_key(resp.text[:200], self._api_key)}"
                if attempt < self.max_retries:
                    time.sleep(min(2.0**attempt, 16.0))
                    continue
                raise PurpleAirDownloadError(
                    f"PurpleAir server error after {self.max_retries} attempts: {last_error}"
                )

            if resp.status_code != 200:
                body = redact_api_key(resp.text[:300], self._api_key)
                raise PurpleAirDownloadError(
                    f"PurpleAir API returned HTTP {resp.status_code} for {url}: {body}"
                )

            try:
                payload = resp.json()
            except ValueError as exc:
                raise PurpleAirDownloadError(
                    f"PurpleAir API returned non-JSON response for {url}."
                ) from exc

            if not isinstance(payload, dict):
                raise PurpleAirDownloadError(
                    f"Expected JSON object from {url}, got {type(payload).__name__}."
                )
            return payload

        raise PurpleAirDownloadError(f"Request to {url} failed: {last_error}")

    def get_sensor_metadata(
        self,
        sensor_id: str,
        *,
        fields: Iterable[str],
    ) -> dict[str, Any]:
        """Fetch metadata for a single PurpleAir sensor."""
        return self._get(
            f"/sensors/{sensor_id}",
            params={"fields": ",".join(fields)},
        )

    def get_sensor_history(
        self,
        sensor_id: str,
        *,
        start_timestamp: int,
        end_timestamp: int,
        fields: Iterable[str],
        average: int = 60,
    ) -> dict[str, Any]:
        """Fetch historical averaged records for one sensor over [start_timestamp, end_timestamp)."""
        return self._get(
            f"/sensors/{sensor_id}/history",
            params={
                "start_timestamp": start_timestamp,
                "end_timestamp": end_timestamp,
                "average": average,
                "fields": ",".join(fields),
            },
        )


def parse_purpleair_metadata(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract normalized sensor metadata while preserving altitude in original feet."""
    sensor = payload.get("sensor")
    if not isinstance(sensor, dict):
        raise PurpleAirParseError("PurpleAir metadata payload missing 'sensor' object.")

    alt_raw = sensor.get("altitude")
    return {
        "sensor_id": str(sensor.get("sensor_index", payload.get("sensor_index", ""))),
        "name": sensor.get("name"),
        "latitude": float(sensor["latitude"]) if sensor.get("latitude") is not None else np.nan,
        "longitude": float(sensor["longitude"]) if sensor.get("longitude") is not None else np.nan,
        "altitude_ft": float(alt_raw) if alt_raw is not None else np.nan,
        "altitude_original_unit": "feet",
        "location_type": sensor.get("location_type"),
        "hardware": sensor.get("hardware"),
        "firmware_version": sensor.get("firmware_version"),
        "model": sensor.get("model"),
        "date_created_epoch": sensor.get("date_created"),
        "last_seen_epoch": sensor.get("last_seen"),
    }


def parse_purpleair_history_json(
    payload: dict[str, Any],
    *,
    sensor_id: str | None = None,
    on_duplicate: str = "raise",
) -> pd.DataFrame:
    """Parse a PurpleAir /history JSON payload into a UTC-normalized DataFrame.

    Retains ``raw_time_stamp`` (UNIX epoch seconds) and converts ``timestamp``
    to ``datetime64[ns, UTC]`` without filling missing measurements.
    """
    if on_duplicate not in ("raise", "keep_first"):
        raise ValueError(f"Unsupported on_duplicate={on_duplicate!r}.")

    fields = payload.get("fields")
    rows = payload.get("data")
    if not isinstance(fields, list) or not isinstance(rows, list):
        raise PurpleAirParseError("PurpleAir history payload must include 'fields' and 'data' lists.")

    payload_id = payload.get("sensor_index")
    if sensor_id is not None and payload_id is not None and str(payload_id) != str(sensor_id):
        raise PurpleAirParseError(
            f"Sensor ID mismatch: requested '{sensor_id}', payload returned '{payload_id}'."
        )
    resolved_id = str(sensor_id if sensor_id is not None else (payload_id if payload_id is not None else ""))
    if not rows:
        cols = ["timestamp", "raw_time_stamp", "sensor_id"] + [f for f in fields if f != "time_stamp"]
        empty_df = pd.DataFrame(columns=cols)
        empty_df["timestamp"] = pd.to_datetime(empty_df["timestamp"], utc=True)
        return empty_df

    df = pd.DataFrame(rows, columns=fields)
    if "time_stamp" not in df.columns:
        raise PurpleAirParseError("PurpleAir history payload missing 'time_stamp' field.")

    df["raw_time_stamp"] = pd.to_numeric(df["time_stamp"], errors="raise").astype("int64")
    df["timestamp"] = pd.to_datetime(df["raw_time_stamp"], unit="s", utc=True)
    df["sensor_id"] = pd.Series([resolved_id] * len(df), dtype="string")

    for col in fields:
        if col == "time_stamp":
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    if df["timestamp"].duplicated().any():
        if on_duplicate == "raise":
            raise PurpleAirParseError(
                f"Duplicate timestamps detected in PurpleAir history for sensor '{resolved_id}'."
            )
        df = df.drop_duplicates(subset=["timestamp"], keep="first")

    df = df.drop(columns=["time_stamp"]).sort_values("timestamp").reset_index(drop=True)
    ordered_front = ["timestamp", "raw_time_stamp", "sensor_id"]
    other_cols = [c for c in df.columns if c not in ordered_front]
    return df[ordered_front + other_cols]


def validate_chunk_payload(
    payload: dict[str, Any],
    *,
    sensor_id: str,
    chunk: PurpleAirChunk,
    requested_fields: Iterable[str],
    average: int = 60,
) -> pd.DataFrame:
    """Validate a raw PurpleAir chunk JSON against sensor, interval, fields, and duplicates."""
    if not isinstance(payload, dict):
        raise PurpleAirParseError("Saved PurpleAir chunk must be a JSON object.")

    if str(payload.get("sensor_index", "")) != str(sensor_id):
        raise PurpleAirParseError(
            f"Chunk sensor_index {payload.get('sensor_index')!r} != expected '{sensor_id}'."
        )

    if payload.get("start_timestamp") != chunk.start_epoch or payload.get("end_timestamp") != chunk.end_epoch:
        raise PurpleAirParseError(
            f"Chunk timestamp bounds ({payload.get('start_timestamp')}, {payload.get('end_timestamp')}) "
            f"do not match expected ({chunk.start_epoch}, {chunk.end_epoch})."
        )

    if "average" in payload and int(payload["average"]) != int(average):
        raise PurpleAirParseError(
            f"Chunk average={payload.get('average')!r} != expected {average}."
        )

    fields = payload.get("fields")
    if not isinstance(fields, list):
        raise PurpleAirParseError("Chunk payload missing 'fields' list.")

    missing_fields = [f for f in requested_fields if f not in fields]
    if missing_fields or "time_stamp" not in fields:
        raise PurpleAirParseError(
            f"Chunk payload missing required fields: {missing_fields}"
        )

    df = parse_purpleair_history_json(payload, sensor_id=sensor_id, on_duplicate="raise")
    if not df.empty:
        out_of_range = (
            (df["timestamp"] < chunk.start_utc)
            | (df["timestamp"] >= chunk.end_exclusive_utc)
        )
        if out_of_range.any():
            count = int(out_of_range.sum())
            raise PurpleAirParseError(
                f"Chunk for sensor '{sensor_id}' has {count} out-of-range timestamps."
            )
    return df


def audit_purpleair_frame(
    df: pd.DataFrame,
    *,
    start_iso: str,
    end_exclusive_iso: str,
) -> dict[str, Any]:
    """Compute row count, missing hourly timestamps, and per-field missingness."""
    start_ts = pd.Timestamp(start_iso)
    start_ts = start_ts.tz_localize("UTC") if start_ts.tzinfo is None else start_ts.tz_convert("UTC")
    end_ts = pd.Timestamp(end_exclusive_iso)
    end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
    expected_idx = pd.date_range(start=start_ts, end=end_ts, freq="1h", inclusive="left")

    actual_idx = pd.DatetimeIndex(df["timestamp"]) if not df.empty else pd.DatetimeIndex([], tz="UTC")
    missing_ts = expected_idx.difference(actual_idx)

    exclude = {"timestamp", "raw_time_stamp", "sensor_id"}
    value_cols = [c for c in df.columns if c not in exclude]
    missing_pct = {
        col: round(float(df[col].isna().mean() * 100.0), 3) if not df.empty else 100.0
        for col in value_cols
    }

    return {
        "row_count": int(len(df)),
        "unique_timestamps": int(df["timestamp"].nunique()) if not df.empty else 0,
        "expected_hours": int(len(expected_idx)),
        "missing_hours": int(len(missing_ts)),
        "duplicate_hours": int(df["timestamp"].duplicated().sum()) if not df.empty else 0,
        "utc_min": df["timestamp"].min().isoformat() if not df.empty else None,
        "utc_max": df["timestamp"].max().isoformat() if not df.empty else None,
        "missing_pct": missing_pct,
    }


def _save_json_no_overwrite(path: Path, payload: dict[str, Any], *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing raw PurpleAir file without explicit approval: {path}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_purpleair_metadata(
    config: dict[str, Any] | None = None,
    *,
    client: PurpleAirClient | None = None,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
) -> tuple[list[dict[str, Any]], Path]:
    """Fetch and persist raw metadata + parsed summary for all 8 configured sensors."""
    cfg = config if config is not None else load_config()
    data_cfg = cfg["data"]
    pa_cfg = data_cfg["purpleair_source"]
    sensor_ids = [str(s) for s in data_cfg["sensor_ids"]]
    fields = list(pa_cfg["metadata_fields"])

    base_dir = (
        Path(output_dir)
        if output_dir is not None
        else get_project_root() / pa_cfg["metadata_dir"]
    )
    base_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = base_dir / "manifest.json"

    if client is None:
        api_key = get_purpleair_api_key(str(pa_cfg.get("api_key_env_var", "PURPLEAIR_API_KEY")))
        client = PurpleAirClient(
            api_key,
            base_url=str(pa_cfg["base_url"]),
            request_delay_seconds=float(pa_cfg.get("request_delay_seconds", 1.5)),
        )

    records: list[dict[str, Any]] = []
    for idx, sensor_id in enumerate(sensor_ids):
        raw_path = base_dir / f"purpleair_metadata_{sensor_id}.json"
        payload = client.get_sensor_metadata(sensor_id, fields=fields)
        _save_json_no_overwrite(raw_path, payload, overwrite=overwrite)
        parsed = parse_purpleair_metadata(payload)
        parsed["raw_file"] = str(raw_path)
        parsed["retrieved_at_utc"] = datetime.now(timezone.utc).isoformat()
        records.append(parsed)
        if idx + 1 < len(sensor_ids) and client.request_delay_seconds > 0:
            time.sleep(client.request_delay_seconds)

    manifest_payload = {
        "purpose": "PurpleAir sensor metadata verification (altitude retained in original feet).",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sensors": records,
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    return records, manifest_path


def run_purpleair_preflight(
    config: dict[str, Any] | None = None,
    *,
    client: PurpleAirClient | None = None,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
) -> tuple[list[dict[str, Any]], Path]:
    """Retrieve a 2-day hourly preflight sample for all 8 configured sensors."""
    cfg = config if config is not None else load_config()
    data_cfg = cfg["data"]
    pa_cfg = data_cfg["purpleair_source"]
    sensor_ids = [str(s) for s in data_cfg["sensor_ids"]]
    fields = list(pa_cfg["historical_fields"])
    average = int(pa_cfg.get("average_minutes", 60))
    start_iso = str(pa_cfg["preflight_start"])
    end_iso = str(pa_cfg["preflight_end_exclusive"])
    chunks = compute_purpleair_chunks(
        start_iso, end_iso, max_days=int(pa_cfg.get("max_days_per_request", 180))
    )
    if len(chunks) != 1:
        raise ConfigError("Preflight window must fit in a single chunk.")
    chunk = chunks[0]

    base_dir = (
        Path(output_dir)
        if output_dir is not None
        else get_project_root() / pa_cfg["samples_dir"]
    )
    base_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = base_dir / "manifest.json"

    if client is None:
        api_key = get_purpleair_api_key(str(pa_cfg.get("api_key_env_var", "PURPLEAIR_API_KEY")))
        client = PurpleAirClient(
            api_key,
            base_url=str(pa_cfg["base_url"]),
            request_delay_seconds=float(pa_cfg.get("request_delay_seconds", 1.5)),
        )

    entries: list[dict[str, Any]] = []
    for idx, sensor_id in enumerate(sensor_ids):
        raw_path = base_dir / (
            f"purpleair_{sensor_id}_{chunk.start_utc.strftime('%Y-%m-%d')}_"
            f"{chunk.end_exclusive_utc.strftime('%Y-%m-%d')}.json"
        )
        payload = client.get_sensor_history(
            sensor_id,
            start_timestamp=chunk.start_epoch,
            end_timestamp=chunk.end_epoch,
            fields=fields,
            average=average,
        )
        _save_json_no_overwrite(raw_path, payload, overwrite=overwrite)
        df = parse_purpleair_history_json(payload, sensor_id=sensor_id)
        audit = audit_purpleair_frame(df, start_iso=start_iso, end_exclusive_iso=end_iso)
        entries.append(
            {
                "sensor_id": sensor_id,
                "start_utc": start_iso,
                "end_exclusive_utc": end_iso,
                "average_minutes": average,
                "fields_requested": fields,
                "endpoint": f"{pa_cfg['base_url']}/sensors/{sensor_id}/history",
                "query_params": {
                    "start_timestamp": chunk.start_epoch,
                    "end_timestamp": chunk.end_epoch,
                    "average": average,
                    "fields": ",".join(fields),
                },
                "estimated_points_range": {
                    "min": 2 + audit["row_count"] * len(fields),
                    "max": 2 + audit["row_count"] * len(fields) * 2,
                },
                "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                "response_status": "OK",
                "raw_file": str(raw_path),
                **audit,
            }
        )
        if idx + 1 < len(sensor_ids) and client.request_delay_seconds > 0:
            time.sleep(client.request_delay_seconds)

    manifest_payload = {
        "purpose": "PurpleAir 2-day historical preflight sample (not full dataset).",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "samples": entries,
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    return entries, manifest_path


def run_purpleair_full(
    config: dict[str, Any] | None = None,
    *,
    client: PurpleAirClient | None = None,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
    max_points: int | None = None,
) -> tuple[dict[str, Any], Path]:
    """Download the full 2023-2024 PurpleAir dataset with chunk-level resume and budget guard.

    Each sensor is split into <=180-day UTC chunks. Valid saved chunk JSONs are
    reused on resume without repeating API requests unless ``overwrite=True``.
    """
    if max_points is not None and max_points < 0:
        raise ValueError(f"max_points must be non-negative, got {max_points}.")

    cfg = config if config is not None else load_config()
    data_cfg = cfg["data"]
    pa_cfg = data_cfg["purpleair_source"]
    sensor_ids = [str(s) for s in data_cfg["sensor_ids"]]
    fields = list(pa_cfg.get("full_historical_fields", pa_cfg["historical_fields"]))
    average = int(pa_cfg.get("average_minutes", 60))
    max_days = int(pa_cfg.get("max_days_per_request", 180))
    start_iso = str(data_cfg["start"])
    end_iso = str(data_cfg["end_exclusive"])
    chunks = compute_purpleair_chunks(start_iso, end_iso, max_days=max_days)

    base_dir = (
        Path(output_dir)
        if output_dir is not None
        else get_project_root() / pa_cfg["full_dir"]
    )
    base_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = base_dir / "manifest.json"

    existing_chunk_status: dict[str, str] = {}
    if manifest_path.exists() and not overwrite:
        try:
            prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for prev_entry in prev_manifest.get("chunks", []):
                rf = prev_entry.get("raw_file")
                if rf:
                    existing_chunk_status[str(rf)] = str(prev_entry.get("response_status", ""))
        except Exception:
            existing_chunk_status = {}

    if client is None:
        api_key = get_purpleair_api_key(str(pa_cfg.get("api_key_env_var", "PURPLEAIR_API_KEY")))
        client = PurpleAirClient(
            api_key,
            base_url=str(pa_cfg["base_url"]),
            request_delay_seconds=float(pa_cfg.get("request_delay_seconds", 1.5)),
        )

    chunk_entries: list[dict[str, Any]] = []
    sensor_frames: dict[str, list[pd.DataFrame]] = {sid: [] for sid in sensor_ids}
    cumulative_estimated_points = 0
    total_requests = len(sensor_ids) * len(chunks)
    request_counter = 0

    def _write_manifest(status: str, stopping_reason: str | None = None) -> None:
        sensor_summaries: dict[str, Any] = {}
        for sid in sensor_ids:
            parts = sensor_frames[sid]
            if not parts:
                continue
            combined = pd.concat(parts, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
            audit = audit_purpleair_frame(
                combined,
                start_iso=start_iso,
                end_exclusive_iso=end_iso,
            )
            out_of_range_cnt = int(
                (
                    (combined["timestamp"] < pd.Timestamp(start_iso).tz_convert("UTC"))
                    | (combined["timestamp"] >= pd.Timestamp(end_iso).tz_convert("UTC"))
                ).sum()
            ) if not combined.empty else 0
            audit["out_of_range_timestamps"] = out_of_range_cnt
            sensor_summaries[sid] = audit

        manifest_payload: dict[str, Any] = {
            "purpose": "Full 2023-2024 PurpleAir hourly acquisition (raw A/B channels preserved).",
            "status": status,
            "stopping_reason": stopping_reason,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "start_utc": start_iso,
            "end_exclusive_utc": end_iso,
            "fields_requested": fields,
            "average_minutes": average,
            "expected_chunks_total": total_requests,
            "cumulative_estimated_points_spent": cumulative_estimated_points,
            "max_points_budget": max_points,
            "chunks": chunk_entries,
            "sensor_summaries": sensor_summaries,
        }
        manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    for sensor_id in sensor_ids:
        for chunk_idx, chunk in enumerate(chunks):
            request_counter += 1
            raw_path = base_dir / (
                f"purpleair_{sensor_id}_chunk{chunk_idx + 1}_"
                f"{chunk.start_utc.strftime('%Y-%m-%d')}_"
                f"{chunk.end_exclusive_utc.strftime('%Y-%m-%d')}.json"
            )

            reused = False
            invalid_reason: str | None = None
            if raw_path.exists() and not overwrite:
                prev_status = existing_chunk_status.get(str(raw_path))
                if prev_status in ("", "OK", "REUSED"):
                    try:
                        saved_payload = json.loads(raw_path.read_text(encoding="utf-8"))
                        df_chunk = validate_chunk_payload(
                            saved_payload,
                            sensor_id=sensor_id,
                            chunk=chunk,
                            requested_fields=fields,
                            average=average,
                        )
                        reused = True
                    except Exception as exc:
                        invalid_reason = f"Invalid saved chunk re-queued: {exc}"
                else:
                    invalid_reason = f"Previous chunk status={prev_status!r}; re-downloading."

            if reused:
                chunk_audit = audit_purpleair_frame(
                    df_chunk,
                    start_iso=chunk.start_utc.isoformat(),
                    end_exclusive_iso=chunk.end_exclusive_utc.isoformat(),
                )
                sensor_frames[sensor_id].append(df_chunk)
                chunk_entries.append(
                    {
                        "sensor_id": sensor_id,
                        "chunk_index": chunk_idx + 1,
                        "start_utc": chunk.start_utc.isoformat(),
                        "end_exclusive_utc": chunk.end_exclusive_utc.isoformat(),
                        "average_minutes": average,
                        "fields_requested": fields,
                        "response_status": "REUSED",
                        "estimated_points": 0,
                        "raw_file": str(raw_path),
                        **chunk_audit,
                    }
                )
                _write_manifest("IN_PROGRESS")
                continue

            max_chunk_hours = int(
                (chunk.end_exclusive_utc - chunk.start_utc).total_seconds() // 3600
            )
            worst_case_req_pts = estimate_history_request_points(max_chunk_hours, fields)
            if max_points is not None and (cumulative_estimated_points + worst_case_req_pts) > max_points:
                reason = (
                    f"Budget guard stopped before chunk {chunk_idx + 1} of sensor '{sensor_id}': "
                    f"cumulative={cumulative_estimated_points} + worst_case_next={worst_case_req_pts} "
                    f"> max_points={max_points}."
                )
                chunk_entries.append(
                    {
                        "sensor_id": sensor_id,
                        "chunk_index": chunk_idx + 1,
                        "start_utc": chunk.start_utc.isoformat(),
                        "end_exclusive_utc": chunk.end_exclusive_utc.isoformat(),
                        "response_status": "STOPPED_BUDGET_LIMIT",
                        "worst_case_estimated_points": worst_case_req_pts,
                        "raw_file": str(raw_path),
                        "note": reason,
                    }
                )
                _write_manifest("STOPPED_BUDGET_LIMIT", stopping_reason=reason)
                raise PurpleAirBudgetError(reason)

            try:
                payload = client.get_sensor_history(
                    sensor_id,
                    start_timestamp=chunk.start_epoch,
                    end_timestamp=chunk.end_epoch,
                    fields=fields,
                    average=average,
                )
                df_chunk = validate_chunk_payload(
                    payload,
                    sensor_id=sensor_id,
                    chunk=chunk,
                    requested_fields=fields,
                    average=average,
                )
                _save_json_no_overwrite(
                    raw_path,
                    payload,
                    overwrite=(overwrite or invalid_reason is not None),
                )
            except Exception as exc:
                err_reason = f"Failed on sensor '{sensor_id}' chunk {chunk_idx + 1}: {exc}"
                chunk_entries.append(
                    {
                        "sensor_id": sensor_id,
                        "chunk_index": chunk_idx + 1,
                        "start_utc": chunk.start_utc.isoformat(),
                        "end_exclusive_utc": chunk.end_exclusive_utc.isoformat(),
                        "response_status": "ERROR",
                        "error_message": str(exc),
                        "raw_file": str(raw_path),
                    }
                )
                _write_manifest("INTERRUPTED_ERROR", stopping_reason=err_reason)
                raise

            actual_est_pts = estimate_history_request_points(len(df_chunk), fields)
            cumulative_estimated_points += actual_est_pts
            chunk_audit = audit_purpleair_frame(
                df_chunk,
                start_iso=chunk.start_utc.isoformat(),
                end_exclusive_iso=chunk.end_exclusive_utc.isoformat(),
            )
            sensor_frames[sensor_id].append(df_chunk)
            chunk_entries.append(
                {
                    "sensor_id": sensor_id,
                    "chunk_index": chunk_idx + 1,
                    "start_utc": chunk.start_utc.isoformat(),
                    "end_exclusive_utc": chunk.end_exclusive_utc.isoformat(),
                    "average_minutes": average,
                    "fields_requested": fields,
                    "response_status": "OK",
                    "estimated_points": actual_est_pts,
                    "cumulative_estimated_points": cumulative_estimated_points,
                    "invalid_previous_chunk_note": invalid_reason,
                    "raw_file": str(raw_path),
                    **chunk_audit,
                }
            )
            _write_manifest("IN_PROGRESS")

            if request_counter < total_requests and client.request_delay_seconds > 0:
                time.sleep(client.request_delay_seconds)

    _write_manifest("COMPLETED")
    final_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return final_manifest, manifest_path


def main() -> None:
    """CLI entrypoint for PurpleAir auth check, metadata, preflight, and full acquisition."""
    parser = argparse.ArgumentParser(
        description="PurpleAir API credential check, metadata verification, preflight, and full download."
    )
    parser.add_argument(
        "--mode",
        choices=["check-auth", "metadata", "preflight", "full"],
        default="check-auth",
        help="Operation mode (default: check-auth).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly allow overwriting existing raw PurpleAir files.",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=None,
        help="Maximum cumulative estimated API points allowed before stopping (--mode full).",
    )
    args = parser.parse_args()

    cfg = load_config()
    env_var = str(cfg["data"]["purpleair_source"].get("api_key_env_var", "PURPLEAIR_API_KEY"))

    if args.mode == "check-auth":
        _ = get_purpleair_api_key(env_var)
        print(f"Credential check PASSED: '{env_var}' is configured (value redacted).")
        return

    if args.mode == "metadata":
        records, manifest_path = run_purpleair_metadata(cfg, overwrite=args.overwrite)
        print(f"Retrieved metadata for {len(records)} sensors. Manifest: {manifest_path}")
        return

    if args.mode == "preflight":
        entries, manifest_path = run_purpleair_preflight(cfg, overwrite=args.overwrite)
        print(f"Completed preflight for {len(entries)} sensors. Manifest: {manifest_path}")
        return

    manifest, manifest_path = run_purpleair_full(
        cfg,
        overwrite=args.overwrite,
        max_points=args.max_points,
    )
    print(
        f"Full acquisition {manifest['status']} ({len(manifest['chunks'])} chunks, "
        f"est_points={manifest['cumulative_estimated_points_spent']}). Manifest: {manifest_path}"
    )


if __name__ == "__main__":
    main()
