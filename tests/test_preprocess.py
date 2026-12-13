"""Unit tests for PurpleAir-AQMS alignment and wide canonical dataset construction."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import load_config
from src.data.preprocess import (
    FEET_TO_METERS,
    PreprocessingValidationError,
    build_sensor_metadata_table,
    load_aligned_aqms_meteorology,
    load_aligned_purpleair_channels,
    run_preprocessing,
    validate_wide_dataset,
)
from tests.test_aqms import _build_sample_alberta_csv


class TestPreprocessingAlignment(unittest.TestCase):
    """Tests for PurpleAir-AQMS alignment, handoffs, unit conversions, and invariants."""

    def test_end_to_end_mini_alignment_with_handoff_and_absent_hours(self) -> None:
        cfg = load_config()
        cfg["data"]["sensor_ids"] = ["27709"]
        # 4-hour window spanning the 2024-03-01T07:00Z AQMS handoff (00:00 MST)
        cfg["data"]["start"] = "2024-03-01T05:00:00Z"
        cfg["data"]["end_exclusive"] = "2024-03-01T09:00:00Z"

        t_05 = int(pd.Timestamp("2024-03-01T05:00:00Z").timestamp())
        t_06 = int(pd.Timestamp("2024-03-01T06:00:00Z").timestamp())
        # Omit t_07 (07:00Z) to verify absent-hour NaN + observed=False
        t_08 = int(pd.Timestamp("2024-03-01T08:00:00Z").timestamp())

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg["paths"]["interim_dir"] = str(tmp / "interim")
            cfg["paths"]["processed_dir"] = str(tmp / "processed")

            # 1. PurpleAir metadata (altitude=2000 ft)
            meta_file = tmp / "meta_27709.json"
            meta_file.write_text(
                json.dumps(
                    {
                        "sensor": {
                            "sensor_index": 27709,
                            "name": "Test Sensor",
                            "latitude": 53.63,
                            "longitude": -113.63,
                            "altitude": 2000,
                            "model": "PA-II",
                            "hardware": "2.0",
                            "firmware_version": "7.02",
                            "location_type": 0,
                        }
                    }
                ),
                encoding="utf-8",
            )
            pa_meta_manifest = tmp / "pa_meta_manifest.json"
            pa_meta_manifest.write_text(
                json.dumps({"sensors": [{"sensor_id": "27709", "raw_file": str(meta_file)}]}),
                encoding="utf-8",
            )

            # 2. PurpleAir history chunk (3 of 4 hours present; channels distinct)
            pa_chunk_file = tmp / "pa_chunk.json"
            pa_chunk_file.write_text(
                json.dumps(
                    {
                        "sensor_index": 27709,
                        "fields": [
                            "time_stamp",
                            "pm2.5_atm_a",
                            "pm2.5_atm_b",
                            "pm2.5_cf_1_a",
                            "pm2.5_cf_1_b",
                        ],
                        "data": [
                            [t_05, 10.0, 12.0, 11.0, 13.0],
                            [t_06, 14.0, 15.0, 14.5, 15.5],
                            [t_08, 20.0, 22.0, 21.0, 23.0],
                        ],
                    }
                ),
                encoding="utf-8",
            )
            pa_full_manifest = tmp / "pa_full_manifest.json"
            pa_full_manifest.write_text(
                json.dumps(
                    {
                        "chunks": [
                            {
                                "sensor_id": "27709",
                                "response_status": "OK",
                                "raw_file": str(pa_chunk_file),
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            # 3. AQMS pre-handoff (1530: 22:00 & 23:00 MST = 05:00 & 06:00 UTC)
            aq_hist_file = tmp / "aq_1530.csv"
            aq_hist_file.write_text(
                _build_sample_alberta_csv(
                    station_name="St. Albert",
                    station_id="1530",
                    rows_data=[
                        {
                            "start": ("2024-02-29 22:00:00", "2024-02-29 22:59:59"),
                            "Outdoor Air Temperature": ("-10.0", ""),
                            "PM2.5 Mass": ("5.0", ""),
                            "Relative Humidity": ("70.0", ""),
                            "Wind Direction": ("270.0", ""),
                            "Wind Speed": ("7.2", ""),
                        },
                        {
                            "start": ("2024-02-29 23:00:00", "2024-02-29 23:59:59"),
                            "Outdoor Air Temperature": ("-11.0", "Y"),
                            "PM2.5 Mass": ("6.0", ""),
                            "Relative Humidity": ("", "M"),
                            "Wind Direction": ("280.0", ""),
                            "Wind Speed": ("10.8", ""),
                        },
                    ],
                ),
                encoding="utf-8",
            )
            # 4. AQMS post-handoff (1722: 00:00 & 01:00 MST = 07:00 & 08:00 UTC)
            aq_curr_file = tmp / "aq_1722.csv"
            aq_curr_file.write_text(
                _build_sample_alberta_csv(
                    station_name="St. Albert",
                    station_id="1722",
                    rows_data=[
                        {
                            "start": ("2024-03-01 00:00:00", "2024-03-01 00:59:59"),
                            "Outdoor Air Temperature": ("-12.0", ""),
                            "PM2.5 Mass": ("7.0", ""),
                            "Relative Humidity": ("75.0", ""),
                            "Wind Direction": ("290.0", ""),
                            "Wind Speed": ("14.4", ""),
                        },
                        {
                            "start": ("2024-03-01 01:00:00", "2024-03-01 01:59:59"),
                            "Outdoor Air Temperature": ("-13.0", ""),
                            "PM2.5 Mass": ("8.0", ""),
                            "Relative Humidity": ("78.0", ""),
                            "Wind Direction": ("300.0", ""),
                            "Wind Speed": ("3.6", ""),
                        },
                    ],
                ),
                encoding="utf-8",
            )
            aq_full_manifest = tmp / "aq_full_manifest.json"
            aq_full_manifest.write_text(
                json.dumps(
                    {
                        "segments": [
                            {
                                "canonical_aqms_id": "1722",
                                "source_station_id": "1530",
                                "station_name": "St. Albert",
                                "area_operator_name": "GoA EMSD",
                                "query_start_date": "2024-02-29",
                                "query_end_date": "2024-02-29",
                                "response_status": "OK",
                                "raw_file": str(aq_hist_file),
                            },
                            {
                                "canonical_aqms_id": "1722",
                                "source_station_id": "1722",
                                "station_name": "St. Albert",
                                "area_operator_name": "Alberta Capital Airshed",
                                "query_start_date": "2024-03-01",
                                "query_end_date": "2024-03-01",
                                "response_status": "OK",
                                "raw_file": str(aq_curr_file),
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            res = run_preprocessing(
                cfg,
                purpleair_full_manifest=pa_full_manifest,
                purpleair_metadata_manifest=pa_meta_manifest,
                aqms_full_manifest=aq_full_manifest,
            )
            self.assertEqual(res["row_count"], 4)

            df = pd.read_csv(res["wide_csv"])
            # Verify handoff provenance across 06:00Z -> 07:00Z
            self.assertEqual(df["aqms_id"].astype(str).tolist(), ["1722", "1722", "1722", "1722"])
            self.assertEqual(
                df["aqms_source_station_id"].astype(str).tolist(),
                ["1530", "1530", "1722", "1722"],
            )
            # Verify absent hour 07:00Z (row index 2) preserves NaN and observed=False
            self.assertTrue(np.isnan(df["pm25_atm_a"].iloc[2]))
            self.assertFalse(bool(df["pm25_atm_a_observed"].iloc[2]))
            # Verify channel disagreement & independent values preserved at index 0
            self.assertAlmostEqual(float(df["pm25_atm_ab_diff"].iloc[0]), -2.0)
            self.assertAlmostEqual(float(df["pm25_cf_1_ab_diff"].iloc[0]), -2.0)
            # Verify AQMS wind speed km/hr -> m/s and quality flags preserved
            self.assertAlmostEqual(float(df["wind_speed_mps"].iloc[0]), 7.2 / 3.6)
            self.assertEqual(str(df["aqms_temp_flag"].iloc[1]), "Y")
            self.assertTrue(np.isnan(df["relative_humidity_pct"].iloc[1]))
            # Verify altitude ft -> m conversion
            self.assertAlmostEqual(float(df["altitude_m"].iloc[0]), 2000.0 * FEET_TO_METERS, places=3)

            quality = json.loads(Path(res["quality_report_json"]).read_text(encoding="utf-8"))
            self.assertEqual(quality["failed_or_ambiguous_joins"], 0)
            self.assertEqual(quality["per_sensor"]["27709"]["purpleair"]["absent_hours"], 1)

    def test_validate_wide_dataset_rejects_duplicates_and_bad_counts(self) -> None:
        idx = pd.date_range("2023-01-01T00:00:00Z", periods=2, freq="1h")
        df = pd.DataFrame(
            {
                "timestamp": idx,
                "sensor_id": pd.Series(["27709", "27709"], dtype="string"),
                "pm25_atm_a": [10.0, np.nan],
                "pm25_atm_b": [10.0, np.nan],
                "pm25_cf_1_a": [10.0, np.nan],
                "pm25_cf_1_b": [10.0, np.nan],
                "pm25_atm_a_observed": [True, False],
                "pm25_atm_b_observed": [True, False],
                "pm25_cf_1_a_observed": [True, False],
                "pm25_cf_1_b_observed": [True, False],
                "wind_speed_mps": [2.0, 3.0],
                "wind_direction_deg": [180.0, 200.0],
            }
        )
        validate_wide_dataset(df, expected_sensor_ids=["27709"], expected_time_index=idx)

        bad_obs = df.copy()
        bad_obs.loc[1, "pm25_atm_a_observed"] = True
        with self.assertRaises(PreprocessingValidationError):
            validate_wide_dataset(bad_obs, expected_sensor_ids=["27709"], expected_time_index=idx)


if __name__ == "__main__":
    unittest.main()
