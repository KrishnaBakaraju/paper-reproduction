"""Alberta Data Management Platform (AQMS) sample probe, downloader, and parser.

Uses the official Alberta Air Data Warehouse / Data Management Platform:
https://datamanagementplatform.alberta.ca/Ambient/AreaOperatorAmbientMultipleParameters

All source timestamps are parsed using explicit fixed Mountain Standard Time
(UTC-7, no Daylight Saving Time) per Alberta Air Monitoring Directive guidance,
then converted to the configured canonical timezone.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import time
from typing import Any, Iterable

import numpy as np
import pandas as pd
import requests

from src.common.config import ConfigError, get_project_root, load_config


FIXED_MST_OFFSET = timezone(timedelta(hours=-7), name="MST")
BLOCK_WIDTH = 10

PARAMETER_SPEC: dict[str, tuple[str, str, str, float]] = {
    # Source parameter name -> (value_col, flag_col, expected_unit, divisor)
    "Outdoor Air Temperature": ("temperature_c", "temp_flag", "deg c", 1.0),
    "Relative Humidity": ("relative_humidity_pct", "rh_flag", "percent", 1.0),
    "Wind Speed": ("wind_speed_mps", "wsp_flag", "km/hr", 3.6),
    "Wind Direction": ("wind_direction_deg", "wdr_flag", "deg", 1.0),
    "PM2.5 Mass": ("aqms_pm25_ugm3", "pm25_flag", "ug/m3", 1.0),
}


class AQMSDownloadError(RuntimeError):
    """Raised when an Alberta DMP query fails, times out, or returns no records."""


class AQMSParseError(ValueError):
    """Raised when an Alberta DMP CSV export has unexpected structure, units, or duplicates."""


class _VerificationTokenParser(HTMLParser):
    """Extract ASP.NET __RequestVerificationToken hidden input value."""

    def __init__(self) -> None:
        super().__init__()
        self.token: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "input":
            return
        attr_map = dict(attrs)
        if attr_map.get("name") == "__RequestVerificationToken":
            self.token = attr_map.get("value")


@dataclass(frozen=True)
class AQMSStationSegment:
    """Single operator/station-ID period for a canonical AQMS station."""

    canonical_aqms_id: str
    source_station_id: str
    portal_station_key: str
    station_name: str
    area_operator_key: str
    area_operator_name: str
    available_from: str
    available_to: str
    sample_start: str
    sample_end: str


def extract_verification_token(html_text: str) -> str:
    """Extract the anti-forgery __RequestVerificationToken from the portal HTML."""
    parser = _VerificationTokenParser()
    parser.feed(html_text)
    if not parser.token:
        raise AQMSDownloadError(
            "Could not locate '__RequestVerificationToken' in Alberta DMP form HTML."
        )
    return parser.token


def load_aqms_segments(config: dict[str, Any]) -> list[AQMSStationSegment]:
    """Load configured AQMS station segments from configs/data.yaml."""
    aqms_cfg = config.get("data", {}).get("aqms_source")
    if not isinstance(aqms_cfg, dict):
        raise ConfigError("Missing 'data.aqms_source' configuration section.")

    segments_map = aqms_cfg.get("station_segments")
    if not isinstance(segments_map, dict) or not segments_map:
        raise ConfigError("Missing 'data.aqms_source.station_segments' configuration.")

    segments: list[AQMSStationSegment] = []
    for canonical_id, entries in segments_map.items():
        if not isinstance(entries, list) or not entries:
            raise ConfigError(
                f"Station segments for canonical AQMS '{canonical_id}' must be a non-empty list."
            )
        for item in entries:
            segments.append(
                AQMSStationSegment(
                    canonical_aqms_id=str(canonical_id),
                    source_station_id=str(item["source_station_id"]),
                    portal_station_key=str(item["portal_station_key"]),
                    station_name=str(item["station_name"]),
                    area_operator_key=str(item["area_operator_key"]),
                    area_operator_name=str(item["area_operator_name"]),
                    available_from=str(item["available_from"]),
                    available_to=str(item["available_to"]),
                    sample_start=str(item["sample_start"]),
                    sample_end=str(item["sample_end"]),
                )
            )
    return segments


class AlbertaDMPClient:
    """HTTP client for the official Alberta Data Management Platform Ambient portal."""

    FORM_PATH = "/Ambient/AreaOperatorAmbientMultipleParameters"
    STATIONS_PATH = "/Ambient/GetAOStationsForAreaOperator"
    PARAMETERS_PATH = "/Ambient/GetAOParametersForStations"
    STATUS_PATH = "/Home/GetRequestStatus"
    DOWNLOAD_PATH = "/Home/ProcessDownload"

    def __init__(
        self,
        *,
        base_url: str = "https://datamanagementplatform.alberta.ca",
        session: requests.Session | None = None,
        timeout_seconds: float = 20.0,
        poll_interval_seconds: float = 2.0,
        max_poll_attempts: int = 30,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.session = session or requests.Session()
        self.timeout_seconds = timeout_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self.max_poll_attempts = max_poll_attempts

    def _request_with_retry(
        self,
        method: str,
        url: str,
        *,
        max_attempts: int = 3,
        **kwargs: Any,
    ) -> requests.Response:
        """Execute an HTTP request with bounded retry on transient failures."""
        kwargs.setdefault("timeout", self.timeout_seconds)
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                resp = self.session.request(method, url, **kwargs)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_attempts:
                    time.sleep(min(2.0 * attempt, 6.0))
                    continue
                return resp
            except requests.RequestException as exc:
                last_exc = exc
                if attempt < max_attempts:
                    time.sleep(min(2.0 * attempt, 6.0))
                    continue
                raise AQMSDownloadError(
                    f"{method} {url} failed after {max_attempts} attempts: {exc}"
                ) from exc
        assert last_exc is not None
        raise AQMSDownloadError(f"{method} {url} failed: {last_exc}")

    def fetch_form_token(self) -> str:
        """Load the Ambient search form and return a fresh anti-forgery token."""
        url = f"{self.base_url}{self.FORM_PATH}"
        resp = self._request_with_retry("GET", url)
        if resp.status_code != 200:
            raise AQMSDownloadError(
                f"GET {url} returned HTTP {resp.status_code}."
            )
        return extract_verification_token(resp.text)

    def get_stations(
        self,
        area_operator_key: str,
        *,
        collection_type: str = "Continuous",
    ) -> list[dict[str, str]]:
        """Fetch available stations for an area operator."""
        url = f"{self.base_url}{self.STATIONS_PATH}"
        resp = self._request_with_retry(
            "POST",
            url,
            data={
                "AreaOperatorKeys": f"{area_operator_key};",
                "CollectionType": collection_type,
            },
        )
        if resp.status_code != 200:
            raise AQMSDownloadError(
                f"POST {url} returned HTTP {resp.status_code}."
            )
        payload = resp.json()
        if not isinstance(payload, list):
            raise AQMSDownloadError(f"Unexpected stations payload: {payload!r}")
        return payload

    def get_parameters(
        self,
        area_operator_key: str,
        portal_station_key: str,
        *,
        collection_type: str = "Continuous",
    ) -> list[dict[str, str]]:
        """Fetch available parameters for a station."""
        url = f"{self.base_url}{self.PARAMETERS_PATH}"
        resp = self._request_with_retry(
            "POST",
            url,
            data={
                "AreaOperatorKeys": f"{area_operator_key};",
                "StationKeys": f"{portal_station_key};",
                "CollectionType": collection_type,
            },
        )
        if resp.status_code != 200:
            raise AQMSDownloadError(
                f"POST {url} returned HTTP {resp.status_code}."
            )
        payload = resp.json()
        if not isinstance(payload, list):
            raise AQMSDownloadError(f"Unexpected parameters payload: {payload!r}")
        return payload

    def request_export(
        self,
        *,
        area_operator_key: str,
        portal_station_key: str,
        parameter_keys: Iterable[str],
        start_date: str,
        end_date: str,
        collection_type: str = "Continuous",
        good_quality_only: bool = False,
        include_qa_qc: bool = False,
        additional_metadata: bool = True,
    ) -> str:
        """Submit an export job and return its polling token."""
        param_list = [str(k) for k in parameter_keys if str(k).strip()]
        if not param_list:
            raise AQMSDownloadError("At least one parameter key is required for export.")

        token = self.fetch_form_token()
        url = f"{self.base_url}{self.FORM_PATH}"
        resp = self._request_with_retry(
            "POST",
            url,
            headers={
                "X-Requested-With": "XMLHttpRequest",
                "Referer": url,
            },
            data={
                "SelectedAreaOperatorKeys": f"{area_operator_key};",
                "SelectedStationKeys": f"{portal_station_key};",
                "SelectedParameterKeys": ";".join(param_list) + ";",
                "IsNoRecordFound": "False",
                "AreaOperatorKeys": area_operator_key,
                "StationKeys": portal_station_key,
                "ParameterKeys": param_list,
                "StartDate": start_date,
                "EndDate": end_date,
                "CollectionType": collection_type,
                "IsGoodQuality": "1" if good_quality_only else "0",
                "IncludeQaQcSamples": "1" if include_qa_qc else "0",
                "AdditionalMetadata": "1" if additional_metadata else "0",
                "__RequestVerificationToken": token,
            },
        )
        if resp.status_code != 200:
            raise AQMSDownloadError(
                f"Export submission failed with HTTP {resp.status_code}."
            )
        try:
            payload = resp.json()
        except ValueError as exc:
            raise AQMSDownloadError(
                "Export submission did not return valid JSON."
            ) from exc

        if not isinstance(payload, dict):
            raise AQMSDownloadError(f"Unexpected export response: {payload!r}")

        if payload.get("error") or payload.get("isNoRecordFound"):
            msg = payload.get("message") or "Unknown portal export error."
            raise AQMSDownloadError(f"Alberta DMP export rejected: {msg}")

        job_token = payload.get("token")
        if not isinstance(job_token, str) or not job_token.strip():
            raise AQMSDownloadError(
                f"Alberta DMP export response missing token: {payload!r}"
            )
        return job_token

    def poll_export_status(self, job_token: str) -> None:
        """Poll GetRequestStatus until the export job completes."""
        url = f"{self.base_url}{self.STATUS_PATH}"
        last_status = ""
        for _ in range(self.max_poll_attempts):
            resp = self._request_with_retry(
                "GET",
                url,
                params={"token": job_token},
            )
            if resp.status_code != 200:
                raise AQMSDownloadError(
                    f"Export status poll returned HTTP {resp.status_code}."
                )
            last_status = resp.text.strip().strip('"')
            if last_status == "OK":
                return
            if last_status.upper().startswith("ERROR"):
                raise AQMSDownloadError(f"Export job failed: {last_status}")
            time.sleep(self.poll_interval_seconds)

        raise AQMSDownloadError(
            f"Timed out waiting for export token '{job_token}' (last status={last_status!r})."
        )

    def download_export_bytes(self, job_token: str) -> bytes:
        """Download the completed raw CSV bytes for an export token."""
        url = f"{self.base_url}{self.DOWNLOAD_PATH}"
        resp = self._request_with_retry(
            "GET",
            url,
            params={"token": job_token},
        )
        if resp.status_code != 200:
            raise AQMSDownloadError(
                f"ProcessDownload returned HTTP {resp.status_code}."
            )
        if not resp.content.strip():
            raise AQMSDownloadError("Downloaded AQMS export is empty.")
        return resp.content


def resolve_parameter_keys(
    available_params: list[dict[str, str]],
    target_acronyms: Iterable[str],
) -> tuple[list[str], list[str]]:
    """Match target parameter acronyms (e.g. 'TEMP', 'WSP') to portal keys/names."""
    wanted = [str(a).strip() for a in target_acronyms]
    matched_keys: list[str] = []
    matched_names: list[str] = []

    for acronym in wanted:
        matches = [
            p
            for p in available_params
            if p.get("text", "").endswith(f"/ {acronym}")
            or f"/ {acronym} " in p.get("text", "")
        ]
        if not matches:
            continue
        matched_keys.append(str(matches[0]["value"]))
        matched_names.append(str(matches[0]["text"]))
    return matched_keys, matched_names


def parse_fixed_mst_timestamp(raw_ts: str, target_timezone: str = "UTC") -> pd.Timestamp:
    """Parse an Alberta DMP timestamp as fixed MST (UTC-7, no DST) and convert."""
    text = raw_ts.strip()
    if not text:
        raise AQMSParseError("Encountered empty timestamp in AQMS CSV.")
    naive = datetime.strptime(text, "%Y-%m-%d %H:%M:%S")
    mst_dt = naive.replace(tzinfo=FIXED_MST_OFFSET)
    return pd.Timestamp(mst_dt).tz_convert(target_timezone)


def parse_aqms_csv(
    csv_text: str,
    *,
    canonical_aqms_id: str | None = None,
    target_timezone: str = "UTC",
    on_duplicate: str = "raise",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse an unmodified Alberta DMP multi-parameter horizontal CSV export.

    Returns a normalized station-hour DataFrame (preserving raw timestamp strings,
    source station ID, quality flags, and NaNs) along with extracted header metadata.
    """
    if on_duplicate not in ("raise", "keep_first", "keep_last"):
        raise ValueError(
            f"Unsupported on_duplicate={on_duplicate!r}; use 'raise', 'keep_first', or 'keep_last'."
        )

    rows = list(csv.reader(io.StringIO(csv_text)))
    header_idx: int | None = None
    for idx, row in enumerate(rows):
        if row and row[0].strip() == "Interval Start":
            header_idx = idx
            break

    if header_idx is None:
        raise AQMSParseError("Could not locate 'Interval Start' header row in AQMS CSV.")

    data_header = rows[header_idx]
    if len(data_header) % BLOCK_WIDTH != 0 or len(data_header) == 0:
        raise AQMSParseError(
            f"Unexpected AQMS header column count {len(data_header)}; expected multiple of {BLOCK_WIDTH}."
        )
    n_blocks = len(data_header) // BLOCK_WIDTH

    # Extract per-block metadata from lines above header_idx
    block_meta: list[dict[str, str]] = [{} for _ in range(n_blocks)]
    report_meta: dict[str, str] = {}
    for meta_row in rows[:header_idx]:
        if not meta_row:
            continue
        first_key = meta_row[0].strip().rstrip(":")
        if len(meta_row) >= 2 and len(meta_row) < n_blocks * BLOCK_WIDTH:
            report_meta[first_key] = meta_row[1].strip()
            continue
        for b in range(n_blocks):
            offset = b * BLOCK_WIDTH
            if offset + 1 < len(meta_row):
                key = meta_row[offset].strip().rstrip(":")
                val = meta_row[offset + 1].strip()
                if key:
                    block_meta[b][key] = val

    # Validate each parameter block and assemble long-to-wide records
    records_by_time: dict[str, dict[str, Any]] = {}
    duplicate_events: list[tuple[str, str]] = []
    parameter_units: dict[str, str] = {}

    first_block = block_meta[0]
    source_station_id = first_block.get("Station Id", "")
    station_name = first_block.get("Station Name", "")
    area_operator = first_block.get("Area Operator", "")
    lat_str = first_block.get("Station Latitude", "")
    lon_str = first_block.get("Station Longitude", "")
    station_lat = float(lat_str) if lat_str else np.nan
    station_lon = float(lon_str) if lon_str else np.nan

    for b in range(n_blocks):
        meta = block_meta[b]
        param_name = meta.get("Parameter", "")
        unit = meta.get("Unit", "")
        if param_name not in PARAMETER_SPEC:
            raise AQMSParseError(f"Unsupported AQMS parameter in CSV: {param_name!r}")

        val_col, flag_col, expected_unit, divisor = PARAMETER_SPEC[param_name]
        unit_norm = unit.strip().lower()
        parameter_units[param_name] = unit
        if unit_norm != expected_unit:
            if param_name == "Wind Speed" and unit_norm == "m/s":
                divisor = 1.0
            else:
                raise AQMSParseError(
                    f"Unexpected unit {unit!r} for '{param_name}'; expected {expected_unit!r}."
                )

        offset = b * BLOCK_WIDTH
        seen_in_block: set[str] = set()
        for data_row in rows[header_idx + 1 :]:
            if not data_row or all(not cell.strip() for cell in data_row):
                continue
            if offset + 3 >= len(data_row):
                continue
            raw_start = data_row[offset].strip()
            raw_end = data_row[offset + 1].strip()
            raw_val = data_row[offset + 2].strip()
            raw_flag = data_row[offset + 3].strip()
            if not raw_start:
                continue

            if raw_start in seen_in_block:
                duplicate_events.append((param_name, raw_start))
                if on_duplicate == "raise":
                    raise AQMSParseError(
                        f"Duplicate timestamp {raw_start!r} for '{param_name}' in station '{source_station_id}'."
                    )
                if on_duplicate == "keep_first":
                    continue
            seen_in_block.add(raw_start)

            parsed_val = float(raw_val) / divisor if raw_val != "" else np.nan

            if raw_start not in records_by_time:
                records_by_time[raw_start] = {
                    "timestamp": parse_fixed_mst_timestamp(
                        raw_start, target_timezone=target_timezone
                    ),
                    "raw_interval_start": raw_start,
                    "raw_interval_end": raw_end,
                    "canonical_aqms_id": str(canonical_aqms_id or source_station_id),
                    "source_station_id": str(source_station_id),
                    "station_name": station_name,
                    "area_operator": area_operator,
                    "station_latitude": station_lat,
                    "station_longitude": station_lon,
                }
            records_by_time[raw_start][val_col] = parsed_val
            records_by_time[raw_start][flag_col] = raw_flag if raw_flag else None

    df = pd.DataFrame(list(records_by_time.values()))
    if not df.empty:
        df = df.sort_values("timestamp").reset_index(drop=True)

    metadata = {
        "report_meta": report_meta,
        "source_station_id": source_station_id,
        "canonical_aqms_id": str(canonical_aqms_id or source_station_id),
        "station_name": station_name,
        "area_operator": area_operator,
        "station_latitude": station_lat,
        "station_longitude": station_lon,
        "parameter_units": parameter_units,
        "collection_type": first_block.get("Collection Type", ""),
        "time_code": first_block.get("Time Code", ""),
        "source_timezone_assumption": "Fixed MST (UTC-7, no DST) per Alberta Air Monitoring Directive",
        "duplicate_events": duplicate_events,
    }
    return df, metadata


def compute_segment_query_bounds(
    seg: AQMSStationSegment,
    data_cfg: dict[str, Any],
) -> tuple[str, str]:
    """Compute inclusive MST query (start_date, end_date) for full canonical UTC coverage."""
    study_start = pd.Timestamp(data_cfg["start"])
    if study_start.tzinfo is None:
        study_start = study_start.tz_localize("UTC")
    else:
        study_start = study_start.tz_convert("UTC")

    study_end_excl = pd.Timestamp(data_cfg["end_exclusive"])
    if study_end_excl.tzinfo is None:
        study_end_excl = study_end_excl.tz_localize("UTC")
    else:
        study_end_excl = study_end_excl.tz_convert("UTC")

    last_required_utc = study_end_excl - pd.Timedelta(hours=1)
    mst_study_start_date = study_start.tz_convert(FIXED_MST_OFFSET).strftime("%Y-%m-%d")
    mst_study_end_date = last_required_utc.tz_convert(FIXED_MST_OFFSET).strftime("%Y-%m-%d")
    utc_start_date = study_start.strftime("%Y-%m-%d")
    utc_end_date = last_required_utc.strftime("%Y-%m-%d")

    query_start = (
        mst_study_start_date
        if seg.available_from == utc_start_date
        else seg.available_from
    )
    query_end = (
        mst_study_end_date
        if seg.available_to == utc_end_date
        else seg.available_to
    )
    return query_start, query_end


def _download_aqms_segments(
    *,
    mode: str,
    config: dict[str, Any] | None = None,
    client: AlbertaDMPClient | None = None,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
) -> tuple[list[dict[str, Any]], Path]:
    """Download sample or full-period AQMS CSVs for all configured station segments."""
    if mode not in ("sample", "full"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'sample' or 'full'.")

    cfg = config if config is not None else load_config()
    data_cfg = cfg["data"]
    aqms_cfg = data_cfg["aqms_source"]
    target_tz = str(data_cfg["timezone"])
    segments = load_aqms_segments(cfg)

    default_dir = aqms_cfg["samples_dir"] if mode == "sample" else aqms_cfg["full_dir"]
    base_dir = (
        Path(output_dir)
        if output_dir is not None
        else get_project_root() / default_dir
    )
    base_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = base_dir / "manifest.json"

    dmp = client or AlbertaDMPClient(
        base_url=str(aqms_cfg["base_url"]),
        max_poll_attempts=30 if mode == "sample" else 120,
    )
    target_acronyms = list(aqms_cfg["required_parameters"]) + list(
        aqms_cfg.get("optional_audit_parameters", [])
    )
    collection_type = str(aqms_cfg.get("collection_type", "Continuous"))

    entries: list[dict[str, Any]] = []
    failures: list[str] = []

    for seg in segments:
        if mode == "sample":
            start_date, end_date = seg.sample_start, seg.sample_end
        else:
            start_date, end_date = compute_segment_query_bounds(seg, data_cfg)

        filename = (
            f"aqms_{seg.canonical_aqms_id}_src{seg.source_station_id}_"
            f"{start_date}_{end_date}.csv"
        )
        raw_path = base_dir / filename
        if raw_path.exists() and not overwrite:
            raise FileExistsError(
                f"Refusing to overwrite existing raw AQMS file without explicit approval: {raw_path}"
            )

        try:
            avail_params = dmp.get_parameters(
                seg.area_operator_key,
                seg.portal_station_key,
                collection_type=collection_type,
            )
            param_keys, param_names = resolve_parameter_keys(avail_params, target_acronyms)
            if len(param_keys) < len(aqms_cfg["required_parameters"]):
                raise AQMSDownloadError(
                    f"Station {seg.source_station_id} ({seg.station_name}) is missing required parameters; "
                    f"found {param_names}."
                )

            job_token = dmp.request_export(
                area_operator_key=seg.area_operator_key,
                portal_station_key=seg.portal_station_key,
                parameter_keys=param_keys,
                start_date=start_date,
                end_date=end_date,
                collection_type=collection_type,
                good_quality_only=False,
                include_qa_qc=False,
                additional_metadata=True,
            )
            dmp.poll_export_status(job_token)
            raw_bytes = dmp.download_export_bytes(job_token)
            raw_path.write_bytes(raw_bytes)

            parsed_df, parsed_meta = parse_aqms_csv(
                raw_bytes.decode("utf-8", errors="replace"),
                canonical_aqms_id=seg.canonical_aqms_id,
                target_timezone=target_tz,
            )

            entries.append(
                {
                    "canonical_aqms_id": seg.canonical_aqms_id,
                    "source_station_id": seg.source_station_id,
                    "portal_station_key": seg.portal_station_key,
                    "station_name": seg.station_name,
                    "area_operator_key": seg.area_operator_key,
                    "area_operator_name": seg.area_operator_name,
                    "query_start_date": start_date,
                    "query_end_date": end_date,
                    "parameters_requested": param_names,
                    "parameter_units": parsed_meta["parameter_units"],
                    "collection_type": parsed_meta["collection_type"],
                    "time_code": parsed_meta["time_code"],
                    "station_latitude": parsed_meta["station_latitude"],
                    "station_longitude": parsed_meta["station_longitude"],
                    "source_url": str(aqms_cfg["portal_url"]),
                    "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                    "response_status": "OK",
                    "row_count": int(len(parsed_df)),
                    "raw_file": str(raw_path),
                    "source_timezone_assumption": parsed_meta["source_timezone_assumption"],
                    "canonical_timezone": target_tz,
                }
            )
        except Exception as exc:
            failures.append(f"{seg.canonical_aqms_id}/src={seg.source_station_id}: {exc}")
            entries.append(
                {
                    "canonical_aqms_id": seg.canonical_aqms_id,
                    "source_station_id": seg.source_station_id,
                    "portal_station_key": seg.portal_station_key,
                    "station_name": seg.station_name,
                    "area_operator_key": seg.area_operator_key,
                    "area_operator_name": seg.area_operator_name,
                    "query_start_date": start_date,
                    "query_end_date": end_date,
                    "source_url": str(aqms_cfg["portal_url"]),
                    "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                    "response_status": "ERROR",
                    "error_message": str(exc),
                    "row_count": 0,
                    "raw_file": str(raw_path),
                    "canonical_timezone": target_tz,
                }
            )

    purpose = (
        "AQMS sample probe for metadata, handoff, unit, and timezone verification (not full dataset)."
        if mode == "sample"
        else "Full 2023-2024 Alberta AQMS raw acquisition for Edmonton reproduction."
    )
    manifest_payload = {
        "purpose": purpose,
        "mode": mode,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_timezone_assumption": "Fixed MST (UTC-7, no DST) per Alberta Air Monitoring Directive",
        "samples" if mode == "sample" else "segments": entries,
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    if failures:
        raise AQMSDownloadError(
            f"AQMS {mode} download failed for {len(failures)} segment(s): "
            + "; ".join(failures)
        )
    return entries, manifest_path


def download_aqms_samples(
    config: dict[str, Any] | None = None,
    *,
    client: AlbertaDMPClient | None = None,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
) -> tuple[list[dict[str, Any]], Path]:
    """Download small sample CSVs for all configured AQMS station segments and write manifest."""
    return _download_aqms_segments(
        mode="sample",
        config=config,
        client=client,
        output_dir=output_dir,
        overwrite=overwrite,
    )


def download_aqms_full(
    config: dict[str, Any] | None = None,
    *,
    client: AlbertaDMPClient | None = None,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
) -> tuple[list[dict[str, Any]], Path]:
    """Download full-period 2023-2024 AQMS CSVs for all configured station segments."""
    return _download_aqms_segments(
        mode="full",
        config=config,
        client=client,
        output_dir=output_dir,
        overwrite=overwrite,
    )


def audit_aqms_exports(
    manifest_path: str | Path,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and summarize downloaded AQMS raw CSVs, flags, handoffs, and UTC coverage."""
    cfg = config if config is not None else load_config()
    data_cfg = cfg["data"]
    target_tz = str(data_cfg["timezone"])

    study_start = pd.Timestamp(data_cfg["start"])
    study_start = study_start.tz_localize("UTC") if study_start.tzinfo is None else study_start.tz_convert("UTC")
    study_end_excl = pd.Timestamp(data_cfg["end_exclusive"])
    study_end_excl = study_end_excl.tz_localize("UTC") if study_end_excl.tzinfo is None else study_end_excl.tz_convert("UTC")
    expected_utc_index = pd.date_range(
        start=study_start.tz_convert(target_tz),
        end=study_end_excl.tz_convert(target_tz),
        freq=str(data_cfg["frequency"]),
        inclusive="left",
    )

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    entries = manifest.get("segments") or manifest.get("samples") or []

    segment_reports: list[dict[str, Any]] = []
    frames_by_canonical: dict[str, list[pd.DataFrame]] = {}
    value_cols = [
        "temperature_c",
        "relative_humidity_pct",
        "wind_speed_mps",
        "wind_direction_deg",
        "aqms_pm25_ugm3",
    ]
    flag_cols = ["temp_flag", "rh_flag", "wsp_flag", "wdr_flag", "pm25_flag"]

    for entry in entries:
        if entry.get("response_status") != "OK":
            segment_reports.append(
                {
                    "canonical_aqms_id": entry["canonical_aqms_id"],
                    "source_station_id": entry["source_station_id"],
                    "status": entry.get("response_status"),
                    "error": entry.get("error_message"),
                }
            )
            continue

        raw_path = Path(entry["raw_file"])
        raw_text = raw_path.read_text(encoding="utf-8", errors="replace")
        df, _ = parse_aqms_csv(
            raw_text,
            canonical_aqms_id=str(entry["canonical_aqms_id"]),
            target_timezone=target_tz,
            on_duplicate="raise",
        )
        frames_by_canonical.setdefault(str(entry["canonical_aqms_id"]), []).append(df)

        q_start = parse_fixed_mst_timestamp(f"{entry['query_start_date']} 00:00:00", target_timezone=target_tz)
        q_end = parse_fixed_mst_timestamp(f"{entry['query_end_date']} 23:00:00", target_timezone=target_tz)
        expected_seg_idx = pd.date_range(start=q_start, end=q_end, freq="1h")
        actual_ts = pd.DatetimeIndex(df["timestamp"])
        missing_seg_ts = expected_seg_idx.difference(actual_ts)

        missing_pct = {
            col: round(float(df[col].isna().mean() * 100.0), 3) if col in df.columns else 100.0
            for col in value_cols
        }
        flag_counts = {
            fcol: {
                ("NONE" if k is None or (isinstance(k, float) and np.isnan(k)) else str(k)): int(v)
                for k, v in df[fcol].value_counts(dropna=False).items()
            }
            if fcol in df.columns
            else {}
            for fcol in flag_cols
        }

        segment_reports.append(
            {
                "canonical_aqms_id": str(entry["canonical_aqms_id"]),
                "source_station_id": str(entry["source_station_id"]),
                "area_operator": entry.get("area_operator_name"),
                "raw_rows": int(len(df)),
                "expected_segment_rows": int(len(expected_seg_idx)),
                "missing_segment_hours": int(len(missing_seg_ts)),
                "sample_missing_segment_hours_utc": [ts.isoformat() for ts in missing_seg_ts[:5]],
                "raw_min_mst": str(df["raw_interval_start"].iloc[0]) if not df.empty else None,
                "raw_max_mst": str(df["raw_interval_start"].iloc[-1]) if not df.empty else None,
                "utc_min": df["timestamp"].iloc[0].isoformat() if not df.empty else None,
                "utc_max": df["timestamp"].iloc[-1].isoformat() if not df.empty else None,
                "duplicate_timestamps": int(df.duplicated(subset=["timestamp"]).sum()),
                "missing_pct": missing_pct,
                "flag_counts": flag_counts,
            }
        )

    canonical_reports: list[dict[str, Any]] = []
    for canonical_id, seg_frames in sorted(frames_by_canonical.items()):
        combined = pd.concat(seg_frames, ignore_index=True).sort_values("timestamp")
        dup_count = int(combined.duplicated(subset=["timestamp"]).sum())
        in_window = combined[
            (combined["timestamp"] >= expected_utc_index[0])
            & (combined["timestamp"] <= expected_utc_index[-1])
        ]
        present_idx = pd.DatetimeIndex(in_window["timestamp"].unique())
        missing_canon = expected_utc_index.difference(present_idx)

        handoff_info: dict[str, Any] | None = None
        if len(seg_frames) > 1:
            hist_max = seg_frames[0]["timestamp"].max()
            curr_min = seg_frames[1]["timestamp"].min()
            gap_hours = int((curr_min - hist_max).total_seconds() // 3600) - 1
            overlap_count = int(
                len(pd.DatetimeIndex(seg_frames[0]["timestamp"]).intersection(pd.DatetimeIndex(seg_frames[1]["timestamp"])))
            )
            handoff_info = {
                "last_historical_utc": hist_max.isoformat(),
                "first_current_utc": curr_min.isoformat(),
                "gap_hours_at_handoff": gap_hours,
                "overlap_hours_at_handoff": overlap_count,
            }

        canonical_reports.append(
            {
                "canonical_aqms_id": canonical_id,
                "expected_canonical_hours": int(len(expected_utc_index)),
                "present_canonical_hours": int(len(present_idx)),
                "missing_canonical_hours": int(len(missing_canon)),
                "sample_missing_canonical_utc": [ts.isoformat() for ts in missing_canon[:5]],
                "duplicate_canonical_hours": dup_count,
                "complete_utc_period_covered": bool(
                    len(present_idx) == len(expected_utc_index) and dup_count == 0
                ),
                "handoff": handoff_info,
            }
        )

    return {
        "segment_reports": segment_reports,
        "canonical_reports": canonical_reports,
    }


def main() -> None:
    """CLI entrypoint for AQMS sample probe, full acquisition, or audit."""
    parser = argparse.ArgumentParser(
        description="Alberta AQMS sample/full downloader and coverage audit."
    )
    parser.add_argument(
        "--mode",
        choices=["sample", "full"],
        default="sample",
        help="Download small 2-day samples ('sample') or full 2023-2024 period ('full').",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly allow overwriting existing raw files.",
    )
    parser.add_argument(
        "--audit-manifest",
        default=None,
        help="Path to an existing manifest.json to audit without downloading.",
    )
    args = parser.parse_args()

    if args.audit_manifest:
        report = audit_aqms_exports(args.audit_manifest)
        print(json.dumps(report, indent=2))
        return

    entries, manifest_path = _download_aqms_segments(
        mode=args.mode,
        overwrite=args.overwrite,
    )
    print(f"Downloaded {len(entries)} AQMS {args.mode} segments. Manifest: {manifest_path}")
    for entry in entries:
        print(
            f"  canonical={entry['canonical_aqms_id']} src={entry['source_station_id']} "
            f"({entry['query_start_date']}..{entry['query_end_date']}) "
            f"rows={entry['row_count']} units={entry.get('parameter_units')}"
        )


if __name__ == "__main__":
    main()
