"""Unit tests for PurpleAir API client, chunking, parsing, redaction, and preservation."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import requests

from src.common.config import load_config
from src.data.download_purpleair import (
    PurpleAirAuthError,
    PurpleAirBudgetError,
    PurpleAirClient,
    PurpleAirDownloadError,
    PurpleAirParseError,
    audit_purpleair_frame,
    compute_purpleair_chunks,
    estimate_history_request_points,
    get_purpleair_api_key,
    parse_purpleair_history_json,
    parse_purpleair_metadata,
    redact_api_key,
    run_purpleair_full,
    run_purpleair_metadata,
    run_purpleair_preflight,
    validate_chunk_payload,
)


class TestPurpleAirCredentialsAndRedaction(unittest.TestCase):
    """Tests for secure API key handling and redaction."""

    def test_missing_api_key_raises_auth_error(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(PurpleAirAuthError):
                get_purpleair_api_key("PURPLEAIR_API_KEY")

    def test_api_key_redaction_in_helpers_and_exceptions(self) -> None:
        secret = "FAKE-TEST-SECRET-KEY-987654"
        self.assertEqual(
            redact_api_key(f"error with key={secret} in trace", secret),
            "error with key=[REDACTED] in trace",
        )

        mock_session = MagicMock()
        mock_session.get.return_value = MagicMock(
            status_code=403,
            text=f"Forbidden for key {secret}",
        )
        client = PurpleAirClient(secret, session=mock_session, max_retries=1)
        with self.assertRaises(PurpleAirAuthError) as ctx:
            client.get_sensor_metadata("27709", fields=["name"])
        self.assertNotIn(secret, str(ctx.exception))
        self.assertIn("[REDACTED]", str(ctx.exception))


class TestPurpleAirClientRetryAndRateLimit(unittest.TestCase):
    """Tests for authentication headers, rate limits, retries, and error handling."""

    def test_auth_header_and_rate_limit_retry_succeeds(self) -> None:
        secret = "FAKE-KEY-123"
        mock_session = MagicMock()
        resp_429 = MagicMock(status_code=429, headers={"Retry-After": "0"}, text="rate limit")
        resp_200 = MagicMock(
            status_code=200,
            json=lambda: {"sensor": {"sensor_index": 27709, "name": "Test", "latitude": 53.6, "longitude": -113.6, "altitude": 2200}},
        )
        mock_session.get.side_effect = [resp_429, resp_200]

        client = PurpleAirClient(secret, session=mock_session, max_retries=3)
        payload = client.get_sensor_metadata("27709", fields=["name"])
        self.assertEqual(payload["sensor"]["sensor_index"], 27709)
        _, call_kwargs = mock_session.get.call_args
        self.assertEqual(call_kwargs["headers"]["X-API-Key"], secret)

    def test_transient_exception_retries_and_exhaustion_raises(self) -> None:
        mock_session = MagicMock()
        mock_session.get.side_effect = [
            requests.Timeout("timed out"),
            MagicMock(status_code=200, json=lambda: {"fields": ["time_stamp"], "data": []}),
        ]
        with patch("src.data.download_purpleair.time.sleep", return_value=None):
            client = PurpleAirClient("FAKE-KEY", session=mock_session, max_retries=2)
            out = client.get_sensor_history("27709", start_timestamp=1, end_timestamp=2, fields=["pm2.5_atm"])
        self.assertEqual(out["data"], [])

        mock_session.get.side_effect = None
        mock_session.get.return_value = MagicMock(status_code=503, text="Service Unavailable")
        with patch("src.data.download_purpleair.time.sleep", return_value=None):
            client_fail = PurpleAirClient("FAKE-KEY", session=mock_session, max_retries=2)
            with self.assertRaises(PurpleAirDownloadError):
                client_fail.get_sensor_metadata("27709", fields=["name"])


class TestPurpleAirParsingAndChunking(unittest.TestCase):
    """Tests for chunking, metadata/history parsing, UTC conversion, and missingness audit."""

    def test_180_day_chunk_boundaries_cover_full_2023_2024_without_gaps_or_overlap(self) -> None:
        chunks = compute_purpleair_chunks(
            "2023-01-01T00:00:00Z",
            "2025-01-01T00:00:00Z",
            max_days=180,
        )
        self.assertEqual(len(chunks), 5)
        self.assertEqual(chunks[0].start_utc, pd.Timestamp("2023-01-01T00:00:00Z"))
        self.assertEqual(chunks[-1].end_exclusive_utc, pd.Timestamp("2025-01-01T00:00:00Z"))

        total_hours = 0
        for idx, ch in enumerate(chunks):
            span_hours = int((ch.end_exclusive_utc - ch.start_utc).total_seconds() // 3600)
            self.assertLessEqual(span_hours, 180 * 24)
            total_hours += span_hours
            if idx + 1 < len(chunks):
                self.assertEqual(ch.end_exclusive_utc, chunks[idx + 1].start_utc)
        self.assertEqual(total_hours, 17544)

    def test_metadata_parsing_preserves_altitude_in_feet(self) -> None:
        payload = {
            "sensor": {
                "sensor_index": 27709,
                "name": "St. Albert PA",
                "latitude": 53.6305,
                "longitude": -113.6256,
                "altitude": 2200,
                "location_type": 0,
                "date_created": 1550000000,
                "last_seen": 1735689600,
            }
        }
        meta = parse_purpleair_metadata(payload)
        self.assertEqual(meta["sensor_id"], "27709")
        self.assertEqual(meta["altitude_ft"], 2200.0)
        self.assertEqual(meta["altitude_original_unit"], "feet")

    def test_history_parsing_utc_missing_hours_and_duplicates(self) -> None:
        t0 = int(pd.Timestamp("2023-06-01T00:00:00Z").timestamp())
        t2 = int(pd.Timestamp("2023-06-01T02:00:00Z").timestamp())
        payload = {
            "sensor_index": 27709,
            "fields": ["time_stamp", "pm2.5_atm", "pm2.5_cf_1", "pm2.5_alt"],
            "data": [
                [t0, 12.4, 13.1, 10.2],
                [t2, None, 8.5, 7.1],  # t1 (01:00Z) missing completely; pm2.5_atm missing at t2
            ],
        }
        df = parse_purpleair_history_json(payload, sensor_id="27709")
        self.assertEqual(len(df), 2)
        self.assertEqual(df["timestamp"].iloc[0], pd.Timestamp("2023-06-01T00:00:00Z"))
        self.assertEqual(int(df["raw_time_stamp"].iloc[0]), t0)
        self.assertTrue(np.isnan(df["pm2.5_atm"].iloc[1]))

        audit = audit_purpleair_frame(
            df,
            start_iso="2023-06-01T00:00:00Z",
            end_exclusive_iso="2023-06-01T03:00:00Z",
        )
        self.assertEqual(audit["expected_hours"], 3)
        self.assertEqual(audit["row_count"], 2)
        self.assertEqual(audit["missing_hours"], 1)
        self.assertEqual(audit["duplicate_hours"], 0)
        self.assertEqual(audit["missing_pct"]["pm2.5_atm"], 50.0)

        dup_payload = {
            "sensor_index": 27709,
            "fields": ["time_stamp", "pm2.5_atm"],
            "data": [[t0, 12.4], [t0, 12.9]],
        }
        with self.assertRaises(PurpleAirParseError):
            parse_purpleair_history_json(dup_payload, on_duplicate="raise")

        # Sensor ID mismatch & missing required payload keys must fail loudly
        with self.assertRaises(PurpleAirParseError):
            parse_purpleair_history_json(dup_payload, sensor_id="99999")
        with self.assertRaises(PurpleAirParseError):
            parse_purpleair_history_json({"sensor_index": 27709, "fields": ["pm2.5_atm"], "data": [[12.4]]})
        with self.assertRaises(PurpleAirParseError):
            parse_purpleair_metadata({"unexpected": {}})

    def test_raw_preservation_and_no_overwrite_for_metadata_and_preflight(self) -> None:
        cfg = load_config()
        cfg["data"]["sensor_ids"] = ["27709"]

        mock_client = MagicMock(spec=PurpleAirClient)
        mock_client.request_delay_seconds = 0.0
        mock_client.get_sensor_metadata.return_value = {
            "sensor": {
                "sensor_index": 27709,
                "name": "Test Sensor",
                "latitude": 53.63,
                "longitude": -113.62,
                "altitude": 2200,
                "location_type": 0,
            }
        }
        t0 = int(pd.Timestamp("2023-06-01T00:00:00Z").timestamp())
        mock_client.get_sensor_history.return_value = {
            "sensor_index": 27709,
            "fields": ["time_stamp", "pm2.5_atm"],
            "data": [[t0, 11.2]],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            meta_dir = Path(tmpdir) / "metadata"
            samples_dir = Path(tmpdir) / "samples"

            recs, meta_manifest = run_purpleair_metadata(
                cfg, client=mock_client, output_dir=meta_dir, overwrite=False
            )
            self.assertEqual(len(recs), 1)
            self.assertTrue(meta_manifest.exists())
            with self.assertRaises(FileExistsError):
                run_purpleair_metadata(
                    cfg, client=mock_client, output_dir=meta_dir, overwrite=False
                )

            entries, pre_manifest = run_purpleair_preflight(
                cfg, client=mock_client, output_dir=samples_dir, overwrite=False
            )
            self.assertEqual(len(entries), 1)
            self.assertTrue(pre_manifest.exists())
            manifest_text = pre_manifest.read_text(encoding="utf-8")
            self.assertNotIn("X-API-Key", manifest_text)
            with self.assertRaises(FileExistsError):
                run_purpleair_preflight(
                    cfg, client=mock_client, output_dir=samples_dir, overwrite=False
                )


class TestPurpleAirFullResumableAndBudget(unittest.TestCase):
    """Mocked tests for full-period Option C acquisition, resume, validation, and budget guard."""

    @staticmethod
    def _make_chunk_payload(
        sensor_id: str,
        start_ts: int,
        end_ts: int,
        *,
        omit_second_hour: bool = False,
        extra_out_of_range: bool = False,
        duplicate_hour: bool = False,
    ) -> dict[str, object]:
        fields = [
            "time_stamp",
            "pm2.5_atm_a",
            "pm2.5_atm_b",
            "pm2.5_cf_1_a",
            "pm2.5_cf_1_b",
        ]
        rows = [
            [start_ts, 8.1, 8.3, 8.5, 8.7],
        ]
        if not omit_second_hour:
            rows.append([start_ts + 3600, 9.0, 9.2, 9.4, 9.6])
        if duplicate_hour:
            rows.append([start_ts, 8.1, 8.3, 8.5, 8.7])
        if extra_out_of_range:
            rows.append([end_ts, 10.0, 10.0, 10.0, 10.0])  # end_timestamp is exclusive!
        return {
            "sensor_index": int(sensor_id),
            "start_timestamp": start_ts,
            "end_timestamp": end_ts,
            "average": 60,
            "fields": fields,
            "data": rows,
        }

    def test_option_c_worst_case_point_estimate_matches_561488(self) -> None:
        cfg = load_config()
        fields = cfg["data"]["purpleair_source"]["full_historical_fields"]
        self.assertEqual(
            fields,
            ["pm2.5_atm_a", "pm2.5_atm_b", "pm2.5_cf_1_a", "pm2.5_cf_1_b"],
        )
        chunks = compute_purpleair_chunks("2023-01-01T00:00:00Z", "2025-01-01T00:00:00Z", max_days=180)
        self.assertEqual(len(chunks), 5)
        per_sensor = sum(
            estimate_history_request_points(
                int((c.end_exclusive_utc - c.start_utc).total_seconds() // 3600),
                fields,
            )
            for c in chunks
        )
        self.assertEqual(per_sensor * 8, 561488)

    def test_full_download_interruption_and_resume_without_repeated_requests(self) -> None:
        cfg = load_config()
        cfg["data"]["sensor_ids"] = ["27709"]

        mock_client = MagicMock(spec=PurpleAirClient)
        mock_client.request_delay_seconds = 0.0

        call_count = 0

        def _side_effect(sensor_id, *, start_timestamp, end_timestamp, fields, average=60):
            nonlocal call_count
            call_count += 1
            if call_count == 3:
                raise PurpleAirDownloadError("Simulated network drop on chunk 3")
            return self._make_chunk_payload(
                sensor_id,
                start_timestamp,
                end_timestamp,
                omit_second_hour=(call_count == 1),
            )

        mock_client.get_sensor_history.side_effect = _side_effect

        with tempfile.TemporaryDirectory() as tmpdir:
            # Run 1: fails on chunk 3, writes manifest with INTERRUPTED_ERROR and 2 valid chunks
            with self.assertRaises(PurpleAirDownloadError):
                run_purpleair_full(cfg, client=mock_client, output_dir=tmpdir)

            manifest_path = Path(tmpdir) / "manifest.json"
            m1 = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(m1["status"], "INTERRUPTED_ERROR")
            self.assertEqual([c["response_status"] for c in m1["chunks"]], ["OK", "OK", "ERROR"])

            # Run 2: resume with clean client; chunks 1 and 2 must be REUSED (only chunks 3, 4, 5 fetched)
            mock_client_resume = MagicMock(spec=PurpleAirClient)
            mock_client_resume.request_delay_seconds = 0.0
            mock_client_resume.get_sensor_history.side_effect = (
                lambda sensor_id, *, start_timestamp, end_timestamp, fields, average=60: self._make_chunk_payload(
                    sensor_id, start_timestamp, end_timestamp
                )
            )

            m2, _ = run_purpleair_full(cfg, client=mock_client_resume, output_dir=tmpdir)
            self.assertEqual(m2["status"], "COMPLETED")
            self.assertEqual(mock_client_resume.get_sensor_history.call_count, 3)
            self.assertEqual(
                [c["response_status"] for c in m2["chunks"]],
                ["REUSED", "REUSED", "OK", "OK", "OK"],
            )
            summary = m2["sensor_summaries"]["27709"]
            self.assertEqual(summary["expected_hours"], 17544)
            self.assertGreater(summary["missing_hours"], 0)
            self.assertEqual(summary["duplicate_hours"], 0)
            self.assertEqual(summary["out_of_range_timestamps"], 0)

    def test_invalid_saved_chunk_and_error_manifest_trigger_redownload(self) -> None:
        cfg = load_config()
        cfg["data"]["sensor_ids"] = ["27709"]
        chunks = compute_purpleair_chunks("2023-01-01T00:00:00Z", "2025-01-01T00:00:00Z", max_days=180)

        with tempfile.TemporaryDirectory() as tmpdir:
            # Write a corrupt JSON for chunk 1 and wrong-sensor JSON for chunk 2
            p1 = Path(tmpdir) / f"purpleair_27709_chunk1_{chunks[0].start_utc.strftime('%Y-%m-%d')}_{chunks[0].end_exclusive_utc.strftime('%Y-%m-%d')}.json"
            p2 = Path(tmpdir) / f"purpleair_27709_chunk2_{chunks[1].start_utc.strftime('%Y-%m-%d')}_{chunks[1].end_exclusive_utc.strftime('%Y-%m-%d')}.json"
            p1.write_text("{corrupt json", encoding="utf-8")
            p2.write_text(
                json.dumps(self._make_chunk_payload("99999", chunks[1].start_epoch, chunks[1].end_epoch)),
                encoding="utf-8",
            )

            mock_client = MagicMock(spec=PurpleAirClient)
            mock_client.request_delay_seconds = 0.0
            mock_client.get_sensor_history.side_effect = (
                lambda sensor_id, *, start_timestamp, end_timestamp, fields, average=60: self._make_chunk_payload(
                    sensor_id, start_timestamp, end_timestamp
                )
            )

            manifest, _ = run_purpleair_full(cfg, client=mock_client, output_dir=tmpdir)
            self.assertEqual(manifest["status"], "COMPLETED")
            self.assertEqual(mock_client.get_sensor_history.call_count, 5)
            self.assertIsNotNone(manifest["chunks"][0]["invalid_previous_chunk_note"])
            self.assertIsNotNone(manifest["chunks"][1]["invalid_previous_chunk_note"])

    def test_validate_chunk_payload_rejects_out_of_range_duplicates_and_missing_fields(self) -> None:
        chunks = compute_purpleair_chunks("2023-01-01T00:00:00Z", "2025-01-01T00:00:00Z", max_days=180)
        c0 = chunks[0]
        fields = ["pm2.5_atm_a", "pm2.5_atm_b", "pm2.5_cf_1_a", "pm2.5_cf_1_b"]

        out_of_range_payload = self._make_chunk_payload("27709", c0.start_epoch, c0.end_epoch, extra_out_of_range=True)
        with self.assertRaises(PurpleAirParseError):
            validate_chunk_payload(out_of_range_payload, sensor_id="27709", chunk=c0, requested_fields=fields)

        dup_payload = self._make_chunk_payload("27709", c0.start_epoch, c0.end_epoch, duplicate_hour=True)
        with self.assertRaises(PurpleAirParseError):
            validate_chunk_payload(dup_payload, sensor_id="27709", chunk=c0, requested_fields=fields)

        missing_field_payload = self._make_chunk_payload("27709", c0.start_epoch, c0.end_epoch)
        missing_field_payload["fields"] = ["time_stamp", "pm2.5_atm_a"]  # type: ignore[index]
        with self.assertRaises(PurpleAirParseError):
            validate_chunk_payload(missing_field_payload, sensor_id="27709", chunk=c0, requested_fields=fields)

    def test_budget_guard_stops_cleanly_before_exceeding_max_points(self) -> None:
        cfg = load_config()
        cfg["data"]["sensor_ids"] = ["27709"]

        mock_client = MagicMock(spec=PurpleAirClient)
        mock_client.request_delay_seconds = 0.0
        mock_client.get_sensor_history.side_effect = (
            lambda sensor_id, *, start_timestamp, end_timestamp, fields, average=60: self._make_chunk_payload(
                sensor_id, start_timestamp, end_timestamp
            )
        )

        # Worst-case 180-day chunk with 4 Option C fields = 2 + 4320*4 = 17,282 points.
        # Setting max_points=10000 must stop BEFORE making even the 1st request.
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(PurpleAirBudgetError):
                run_purpleair_full(cfg, client=mock_client, output_dir=tmpdir, max_points=10000)

            self.assertEqual(mock_client.get_sensor_history.call_count, 0)
            manifest = json.loads((Path(tmpdir) / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "STOPPED_BUDGET_LIMIT")
            self.assertIn("Budget guard stopped", manifest["stopping_reason"])


if __name__ == "__main__":
    unittest.main()
