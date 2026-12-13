"""Tests for Alberta AQMS sample downloader, CSV parser, unit conversion, and provenance."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from src.common.config import load_config
from src.data.download_aqms import (
    AQMSDownloadError,
    AQMSParseError,
    AlbertaDMPClient,
    audit_aqms_exports,
    compute_segment_query_bounds,
    download_aqms_full,
    download_aqms_samples,
    load_aqms_segments,
    parse_aqms_csv,
    parse_fixed_mst_timestamp,
)


def _build_sample_alberta_csv(
    *,
    station_name: str = "St. Albert",
    station_id: str = "1530",
    area_operator: str = "Government of Alberta Environmental Monitoring and Science Division",
    lat: str = "53.62707057",
    lon: str = "-113.61181420",
    wsp_unit: str = "km/hr",
    rows_data: list[dict[str, tuple[str, str]]] | None = None,
) -> str:
    """Construct a faithful Alberta DMP 5-parameter horizontal-block CSV fixture."""
    params = [
        ("Outdoor Air Temperature", "deg C"),
        ("PM2.5 Mass", "ug/m3"),
        ("Relative Humidity", "percent"),
        ("Wind Direction", "deg"),
        ("Wind Speed", wsp_unit),
    ]

    def _rep_meta(key: str, val: str) -> str:
        cells: list[str] = []
        for _ in params:
            cells.extend([f'"{key}: "', f'"{val}"'] + [""] * 8)
        return ",".join(cells)

    lines = [
        '"Data subject to change at any time.",""',
        '"Station(s) Selected: ","' + f"{station_name}:{station_id}" + '"',
        _rep_meta("Area Operator", area_operator),
        _rep_meta("Station Name", station_name),
        _rep_meta("Station Id", station_id),
        _rep_meta("Station Latitude", lat),
        _rep_meta("Station Longitude", lon),
        _rep_meta("Collection Type", "Continuous"),
        _rep_meta("Time Code", "Hourly"),
    ]

    param_cells: list[str] = []
    unit_cells: list[str] = []
    header_cells: list[str] = []
    for p_name, p_unit in params:
        param_cells.extend([f'"Parameter: "', f'"{p_name}"'] + [""] * 8)
        unit_cells.extend([f'"Unit: "', f'"{p_unit}"'] + [""] * 8)
        header_cells.extend(
            [
                "Interval Start",
                "Interval End",
                "Measurement Value",
                "Flags",
                "Latest Submission Date Time",
                "Comments",
                "General Comments",
                "Method Detection Limit",
                "Submitter File Name",
                "Contravention # (if Applicable)",
            ]
        )
    lines.append(",".join(param_cells))
    lines.append(",".join(unit_cells))
    lines.append(",".join(header_cells))

    if rows_data is None:
        rows_data = [
            {
                "start": ("2023-03-12 01:00:00", "2023-03-12 01:59:59"),
                "Outdoor Air Temperature": ("-4.5", ""),
                "PM2.5 Mass": ("8.2", ""),
                "Relative Humidity": ("74.0", ""),
                "Wind Direction": ("270.0", ""),
                "Wind Speed": ("10.8", ""),
            },
            {
                "start": ("2023-03-12 02:00:00", "2023-03-12 02:59:59"),
                "Outdoor Air Temperature": ("-5.0", ""),
                "PM2.5 Mass": ("", "CAL"),
                "Relative Humidity": ("", "M"),
                "Wind Direction": ("275.0", ""),
                "Wind Speed": ("7.2", "V"),
            },
        ]

    for row in rows_data:
        r_start, r_end = row["start"]
        row_cells: list[str] = []
        for p_name, _ in params:
            val, flag = row[p_name]
            row_cells.extend(
                [r_start, r_end, val, flag, "2023-04-01 00:00:00", "", "", "", "TEST.xml", ""]
            )
        lines.append(",".join(row_cells))

    return "\n".join(lines) + "\n"


class TestAQMSParserAndConversions(unittest.TestCase):
    """Tests for Alberta DMP CSV parsing, fixed-MST timestamps, units, flags, and provenance."""

    def test_expected_source_columns_and_provenance(self) -> None:
        csv_text = _build_sample_alberta_csv(station_id="1530")
        df, meta = parse_aqms_csv(csv_text, canonical_aqms_id="1722")

        expected_cols = {
            "timestamp",
            "raw_interval_start",
            "raw_interval_end",
            "canonical_aqms_id",
            "source_station_id",
            "station_name",
            "area_operator",
            "station_latitude",
            "station_longitude",
            "temperature_c",
            "relative_humidity_pct",
            "wind_speed_mps",
            "wind_direction_deg",
            "aqms_pm25_ugm3",
            "temp_flag",
            "rh_flag",
            "wsp_flag",
            "wdr_flag",
            "pm25_flag",
        }
        self.assertTrue(expected_cols.issubset(set(df.columns)))
        self.assertEqual(df["canonical_aqms_id"].iloc[0], "1722")
        self.assertEqual(df["source_station_id"].iloc[0], "1530")
        self.assertEqual(meta["source_station_id"], "1530")
        self.assertEqual(meta["canonical_aqms_id"], "1722")

    def test_fixed_mst_timestamp_conversion_no_dst(self) -> None:
        # 2023-03-12 02:00:00 does not exist in America/Edmonton DST,
        # but MUST parse cleanly as fixed MST (UTC-7) -> 09:00:00Z.
        ts_spring = parse_fixed_mst_timestamp("2023-03-12 02:00:00", target_timezone="UTC")
        self.assertEqual(ts_spring, pd.Timestamp("2023-03-12T09:00:00Z"))

        ts_fall = parse_fixed_mst_timestamp("2023-11-05 01:00:00", target_timezone="UTC")
        self.assertEqual(ts_fall, pd.Timestamp("2023-11-05T08:00:00Z"))

        csv_text = _build_sample_alberta_csv()
        df, _ = parse_aqms_csv(csv_text, canonical_aqms_id="1722", target_timezone="UTC")
        self.assertEqual(df["raw_interval_start"].tolist(), ["2023-03-12 01:00:00", "2023-03-12 02:00:00"])
        self.assertEqual(
            df["timestamp"].tolist(),
            [pd.Timestamp("2023-03-12T08:00:00Z"), pd.Timestamp("2023-03-12T09:00:00Z")],
        )

    def test_wind_speed_kmhr_to_mps_and_unexpected_unit_rejection(self) -> None:
        csv_text = _build_sample_alberta_csv(wsp_unit="km/hr")
        df, _ = parse_aqms_csv(csv_text, canonical_aqms_id="1722")
        self.assertAlmostEqual(float(df["wind_speed_mps"].iloc[0]), 10.8 / 3.6, places=6)
        self.assertAlmostEqual(float(df["wind_speed_mps"].iloc[1]), 7.2 / 3.6, places=6)

        bad_unit_csv = _build_sample_alberta_csv(wsp_unit="mph")
        with self.assertRaises(AQMSParseError):
            parse_aqms_csv(bad_unit_csv, canonical_aqms_id="1722")

    def test_missing_values_remain_nan_and_flags_preserved(self) -> None:
        csv_text = _build_sample_alberta_csv()
        df, _ = parse_aqms_csv(csv_text, canonical_aqms_id="1722")
        self.assertTrue(np.isnan(df["aqms_pm25_ugm3"].iloc[1]))
        self.assertTrue(np.isnan(df["relative_humidity_pct"].iloc[1]))
        self.assertEqual(df["pm25_flag"].iloc[1], "CAL")
        self.assertEqual(df["rh_flag"].iloc[1], "M")
        self.assertEqual(df["wsp_flag"].iloc[1], "V")

    def test_duplicate_timestamp_handling(self) -> None:
        dup_rows = [
            {
                "start": ("2023-06-01 00:00:00", "2023-06-01 00:59:59"),
                "Outdoor Air Temperature": ("10.0", ""),
                "PM2.5 Mass": ("5.0", ""),
                "Relative Humidity": ("50.0", ""),
                "Wind Direction": ("180.0", ""),
                "Wind Speed": ("3.6", ""),
            },
            {
                "start": ("2023-06-01 00:00:00", "2023-06-01 00:59:59"),
                "Outdoor Air Temperature": ("11.0", ""),
                "PM2.5 Mass": ("6.0", ""),
                "Relative Humidity": ("55.0", ""),
                "Wind Direction": ("190.0", ""),
                "Wind Speed": ("7.2", ""),
            },
        ]
        csv_text = _build_sample_alberta_csv(rows_data=dup_rows)
        with self.assertRaises(AQMSParseError):
            parse_aqms_csv(csv_text, on_duplicate="raise")

        df_first, meta_first = parse_aqms_csv(csv_text, on_duplicate="keep_first")
        self.assertEqual(len(df_first), 1)
        self.assertAlmostEqual(float(df_first["temperature_c"].iloc[0]), 10.0)
        self.assertGreater(len(meta_first["duplicate_events"]), 0)


class TestAQMSClientAndFilePreservation(unittest.TestCase):
    """Tests for AlbertaDMPClient failure handling and raw file preservation."""

    def test_no_data_and_unexpected_response_handling(self) -> None:
        mock_session = MagicMock()
        get_resp = MagicMock(
            status_code=200,
            text='<input name="__RequestVerificationToken" type="hidden" value="tok123" />',
        )
        post_no_data = MagicMock(
            status_code=200,
            json=lambda: {
                "message": "Your search criteria returned no results.",
                "token": "",
                "isNoRecordFound": True,
                "error": True,
            },
        )
        mock_session.get.return_value = get_resp
        mock_session.post.return_value = post_no_data

        client = AlbertaDMPClient(session=mock_session, poll_interval_seconds=0.0)
        with self.assertRaises(AQMSDownloadError):
            client.request_export(
                area_operator_key="5",
                portal_station_key="4600",
                parameter_keys=["21"],
                start_date="2023-06-01",
                end_date="2023-06-02",
            )

        # HTTP 500 error handling
        mock_session.get.return_value = MagicMock(status_code=500, text="Server Error")
        with self.assertRaises(AQMSDownloadError):
            client.fetch_form_token()

    def test_raw_sample_preservation_and_no_silent_overwrite(self) -> None:
        cfg = load_config()
        # Use only the first segment for fast mocked test
        first_seg_id = "1224"
        cfg["data"]["aqms_source"]["station_segments"] = {
            first_seg_id: cfg["data"]["aqms_source"]["station_segments"][first_seg_id]
        }

        sample_bytes = _build_sample_alberta_csv(
            station_name="Edmonton McIntyre", station_id="1224"
        ).encode("utf-8")

        mock_client = MagicMock(spec=AlbertaDMPClient)
        mock_client.get_parameters.return_value = [
            {"value": "115", "text": "Outdoor Air Temperature / TEMP"},
            {"value": "83", "text": "Relative Humidity / RH"},
            {"value": "139", "text": "Wind Speed / WSP (10 meter)"},
            {"value": "132", "text": "Wind Direction / WDR (10 meter)"},
            {"value": "21", "text": "PM2.5 Mass / PM2.5"},
        ]
        mock_client.request_export.return_value = "job-tok-1"
        mock_client.poll_export_status.return_value = None
        mock_client.download_export_bytes.return_value = sample_bytes

        with tempfile.TemporaryDirectory() as tmpdir:
            entries, manifest_path = download_aqms_samples(
                cfg, client=mock_client, output_dir=tmpdir, overwrite=False
            )
            self.assertEqual(len(entries), 1)
            raw_file = Path(entries[0]["raw_file"])
            self.assertTrue(raw_file.exists())
            self.assertEqual(raw_file.read_bytes(), sample_bytes)
            self.assertTrue(manifest_path.exists())

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["samples"][0]["response_status"], "OK")

            # Must refuse to overwrite without explicit overwrite=True
            with self.assertRaises(FileExistsError):
                download_aqms_samples(
                    cfg, client=mock_client, output_dir=tmpdir, overwrite=False
                )

    def test_station_segments_config_matches_four_canonical_stations(self) -> None:
        cfg = load_config()
        segments = load_aqms_segments(cfg)
        canonical_ids = {s.canonical_aqms_id for s in segments}
        self.assertEqual(canonical_ids, {"1224", "1722", "1726", "1724"})
        self.assertEqual(len(segments), 7)

    def test_full_period_mst_query_bounds_cover_first_and_final_utc_hours(self) -> None:
        cfg = load_config()
        data_cfg = cfg["data"]
        segments = load_aqms_segments(cfg)
        bounds_by_src = {
            s.source_station_id: compute_segment_query_bounds(s, data_cfg)
            for s in segments
        }

        # 2023-01-01 00:00 UTC == 2022-12-31 17:00 MST -> start date must be 2022-12-31
        self.assertEqual(bounds_by_src["1224"], ("2022-12-31", "2024-12-31"))
        self.assertEqual(bounds_by_src["1530"], ("2022-12-31", "2024-02-29"))
        self.assertEqual(bounds_by_src["1722"], ("2024-03-01", "2024-12-31"))
        self.assertEqual(bounds_by_src["1029"], ("2022-12-31", "2024-02-29"))
        self.assertEqual(bounds_by_src["1726"], ("2024-03-01", "2024-12-31"))
        self.assertEqual(bounds_by_src["1671"], ("2022-12-31", "2024-02-29"))
        self.assertEqual(bounds_by_src["1724"], ("2024-03-01", "2024-12-31"))

        first_utc = parse_fixed_mst_timestamp("2022-12-31 17:00:00", target_timezone="UTC")
        final_utc = parse_fixed_mst_timestamp("2024-12-31 16:00:00", target_timezone="UTC")
        self.assertEqual(first_utc, pd.Timestamp("2023-01-01T00:00:00Z"))
        self.assertEqual(final_utc, pd.Timestamp("2024-12-31T23:00:00Z"))

    def test_handoff_continuity_and_overlap_detection_in_audit(self) -> None:
        cfg = load_config()
        rows_hist = [
            {
                "start": ("2024-02-29 22:00:00", "2024-02-29 22:59:59"),
                "Outdoor Air Temperature": ("-8.0", ""),
                "PM2.5 Mass": ("5.0", ""),
                "Relative Humidity": ("70.0", ""),
                "Wind Direction": ("180.0", ""),
                "Wind Speed": ("3.6", ""),
            },
            {
                "start": ("2024-02-29 23:00:00", "2024-02-29 23:59:59"),
                "Outdoor Air Temperature": ("-9.0", ""),
                "PM2.5 Mass": ("6.0", ""),
                "Relative Humidity": ("72.0", ""),
                "Wind Direction": ("185.0", ""),
                "Wind Speed": ("7.2", ""),
            },
        ]
        rows_curr = [
            {
                "start": ("2024-03-01 00:00:00", "2024-03-01 00:59:59"),
                "Outdoor Air Temperature": ("-10.0", ""),
                "PM2.5 Mass": ("6.5", ""),
                "Relative Humidity": ("75.0", ""),
                "Wind Direction": ("190.0", ""),
                "Wind Speed": ("5.4", ""),
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            f_hist = tmp / "hist.csv"
            f_curr = tmp / "curr.csv"
            f_hist.write_text(_build_sample_alberta_csv(station_id="1530", rows_data=rows_hist), encoding="utf-8")
            f_curr.write_text(_build_sample_alberta_csv(station_id="1722", rows_data=rows_curr), encoding="utf-8")

            manifest = {
                "segments": [
                    {
                        "canonical_aqms_id": "1722",
                        "source_station_id": "1530",
                        "query_start_date": "2024-02-29",
                        "query_end_date": "2024-02-29",
                        "response_status": "OK",
                        "raw_file": str(f_hist),
                    },
                    {
                        "canonical_aqms_id": "1722",
                        "source_station_id": "1722",
                        "query_start_date": "2024-03-01",
                        "query_end_date": "2024-03-01",
                        "response_status": "OK",
                        "raw_file": str(f_curr),
                    },
                ]
            }
            m_path = tmp / "manifest.json"
            m_path.write_text(json.dumps(manifest), encoding="utf-8")

            report = audit_aqms_exports(m_path, cfg)
            canon = report["canonical_reports"][0]
            self.assertEqual(canon["duplicate_canonical_hours"], 0)
            self.assertEqual(canon["handoff"]["gap_hours_at_handoff"], 0)
            self.assertEqual(canon["handoff"]["overlap_hours_at_handoff"], 0)
            self.assertEqual(canon["handoff"]["last_historical_utc"], "2024-03-01T06:00:00+00:00")
            self.assertEqual(canon["handoff"]["first_current_utc"], "2024-03-01T07:00:00+00:00")

    def test_malformed_csv_and_partial_full_download_failure(self) -> None:
        with self.assertRaises(AQMSParseError):
            parse_aqms_csv("not,a,valid,alberta,export\n1,2,3\n")

        with self.assertRaises(AQMSParseError):
            parse_aqms_csv("Interval Start,Interval End,Measurement Value\n2023-01-01 00:00:00,x,1.0\n")

        cfg = load_config()
        cfg["data"]["aqms_source"]["station_segments"] = {
            "1224": cfg["data"]["aqms_source"]["station_segments"]["1224"]
        }
        failing_client = MagicMock(spec=AlbertaDMPClient)
        failing_client.get_parameters.return_value = [
            {"value": "115", "text": "Outdoor Air Temperature / TEMP"},
            {"value": "83", "text": "Relative Humidity / RH"},
            {"value": "139", "text": "Wind Speed / WSP (10 meter)"},
            {"value": "132", "text": "Wind Direction / WDR (10 meter)"},
        ]
        failing_client.request_export.side_effect = AQMSDownloadError("Simulated portal failure")

        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(AQMSDownloadError):
                download_aqms_full(cfg, client=failing_client, output_dir=tmpdir)
            manifest = json.loads((Path(tmpdir) / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["segments"][0]["response_status"], "ERROR")
            self.assertIn("Simulated portal failure", manifest["segments"][0]["error_message"])


if __name__ == "__main__":
    unittest.main()
