"""Validation and integration tests for Member 1 data foundation.

These tests verify configuration loading, the canonical long-format schema,
schema validator rejection rules, and the synthetic integration dataset
without requiring any external network or API access.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import build_study_time_index, load_config
from src.common.schema import (
    CANONICAL_COLUMNS,
    FLOAT_COLUMNS,
    ID_COLUMNS,
    SchemaValidationError,
    load_processed_data,
    validate_processed_data,
)
from src.data.synthetic import generate_synthetic_dataset, save_synthetic_dataset
from src.data.validate import summarize_coverage


class TestDataConfiguration(unittest.TestCase):
    """Tests for centralized data configuration."""

    def test_load_config_and_study_period(self) -> None:
        cfg = load_config()
        data_cfg = cfg["data"]

        self.assertEqual(data_cfg["start"], "2023-01-01T00:00:00Z")
        self.assertEqual(data_cfg["end_exclusive"], "2025-01-01T00:00:00Z")
        self.assertEqual(data_cfg["frequency"], "1h")
        self.assertEqual(data_cfg["timezone"], "UTC")
        self.assertTrue(data_cfg["timezone_is_provisional"])

        expected_sensors = [
            "27709",
            "52583",
            "24481",
            "24491",
            "24513",
            "53143",
            "53221",
            "53321",
        ]
        self.assertEqual(data_cfg["sensor_ids"], expected_sensors)
        for sensor_id in expected_sensors:
            self.assertIn(sensor_id, data_cfg["sensor_aqms_mapping"])
            self.assertIsInstance(
                data_cfg["sensor_aqms_mapping"][sensor_id]["aqms_id"], str
            )

        study_index = build_study_time_index(data_cfg)
        self.assertEqual(len(study_index), 17544)


class TestSyntheticDataset(unittest.TestCase):
    """Tests for synthetic integration dataset specifications and reproducibility."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_config()
        cls.df = generate_synthetic_dataset(cls.cfg)

    def test_exact_canonical_columns(self) -> None:
        self.assertEqual(tuple(self.df.columns), CANONICAL_COLUMNS)

    def test_expected_row_count_and_sensors(self) -> None:
        self.assertEqual(len(self.df), 17280)
        expected_sensors = [f"PA_SYN_0{i}" for i in range(1, 9)]
        self.assertEqual(sorted(self.df["sensor_id"].unique().tolist()), expected_sensors)

    def test_90_days_hourly_timestamps_per_sensor(self) -> None:
        counts = self.df.groupby("sensor_id")["timestamp"].count()
        self.assertTrue((counts == 2160).all())

        for _, group in self.df.groupby("sensor_id"):
            ts = group["timestamp"].sort_values()
            diffs = ts.diff().dropna()
            self.assertTrue((diffs == pd.Timedelta(hours=1)).all())

    def test_no_duplicate_sensor_timestamps(self) -> None:
        self.assertFalse(
            self.df.duplicated(subset=["sensor_id", "timestamp"]).any()
        )

    def test_data_types(self) -> None:
        self.assertIsInstance(self.df["timestamp"].dtype, pd.DatetimeTZDtype)
        for col in ID_COLUMNS:
            self.assertTrue(pd.api.types.is_string_dtype(self.df[col]))
        for col in FLOAT_COLUMNS:
            self.assertTrue(pd.api.types.is_float_dtype(self.df[col]))
        self.assertTrue(pd.api.types.is_bool_dtype(self.df["pm25_observed"]))

    def test_missing_value_representation_and_pm25_observed_behavior(self) -> None:
        observed = self.df["pm25_observed"]
        pm25 = self.df["pm25"]

        # Deliberately introduced missing observations must exist
        self.assertGreater(int((~observed).sum()), 0)
        self.assertGreater(int(observed.sum()), 0)

        # Missing PM2.5 must be NaN, never zero; observed PM2.5 must be non-NaN
        self.assertTrue(pm25[~observed].isna().all())
        self.assertTrue(pm25[observed].notna().all())

        # Meteorological columns should also preserve missing values as NaN
        met_cols = [
            "temperature_c",
            "relative_humidity_pct",
            "wind_speed_mps",
            "wind_direction_deg",
        ]
        self.assertTrue(any(self.df[col].isna().any() for col in met_cols))

    def test_sensor_specific_characteristics(self) -> None:
        per_sensor = self.df.groupby("sensor_id").agg(
            lat_nunique=("latitude", "nunique"),
            mean_pm25=("pm25", "mean"),
        )
        self.assertTrue((per_sensor["lat_nunique"] == 1).all())
        self.assertEqual(self.df["latitude"].nunique(), 8)
        self.assertGreater(per_sensor["mean_pm25"].nunique(), 1)

    def test_reproducibility_with_seed(self) -> None:
        df_a = generate_synthetic_dataset(self.cfg, seed=42)
        df_b = generate_synthetic_dataset(self.cfg, seed=42)
        df_other = generate_synthetic_dataset(self.cfg, seed=99)

        pd.testing.assert_frame_equal(df_a, df_b)
        self.assertFalse(df_a["pm25"].equals(df_other["pm25"]))

    def test_roundtrip_preserves_missing_observations_and_saved_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "synthetic_test.csv"
            save_synthetic_dataset(self.df, csv_path)
            reloaded = load_processed_data(str(csv_path))

        pd.testing.assert_frame_equal(self.df, reloaded)

        # Verify committed synthetic dataset file if present on disk
        repo_csv = Path(self.cfg["data"]["synthetic"]["output_path"])
        if repo_csv.exists():
            disk_df = load_processed_data(str(repo_csv))
            self.assertEqual(len(disk_df), 17280)
            summary = summarize_coverage(disk_df)
            self.assertEqual(len(summary), 8)
            self.assertTrue((summary["missing_pm25_rows"] > 0).all())


class TestSchemaValidationRules(unittest.TestCase):
    """Negative and edge-case tests for canonical schema validation."""

    def setUp(self) -> None:
        self.valid_df = generate_synthetic_dataset(load_config(), seed=42).iloc[:48].copy()
        # Ensure our small slice still passes validation cleanly
        validate_processed_data(self.valid_df)

    def test_rejects_missing_required_column(self) -> None:
        bad_df = self.valid_df.drop(columns=["pm25_observed"])
        with self.assertRaises(SchemaValidationError):
            validate_processed_data(bad_df)

    def test_rejects_unexpected_extra_column(self) -> None:
        bad_df = self.valid_df.copy()
        bad_df["extra_col"] = 1.0
        with self.assertRaises(SchemaValidationError):
            validate_processed_data(bad_df)

    def test_rejects_invalid_id_dtype(self) -> None:
        bad_df = self.valid_df.copy()
        bad_df["sensor_id"] = np.arange(len(bad_df), dtype=np.int64)
        with self.assertRaises(SchemaValidationError):
            validate_processed_data(bad_df)

    def test_rejects_tz_naive_timestamp(self) -> None:
        bad_df = self.valid_df.copy()
        bad_df["timestamp"] = bad_df["timestamp"].dt.tz_localize(None)
        with self.assertRaises(SchemaValidationError):
            validate_processed_data(bad_df)

    def test_rejects_invalid_pm25_observed_dtype(self) -> None:
        bad_df = self.valid_df.copy()
        bad_df["pm25_observed"] = bad_df["pm25_observed"].astype(np.int64)
        with self.assertRaises(SchemaValidationError):
            validate_processed_data(bad_df)

    def test_rejects_zero_filled_missing_pm25(self) -> None:
        bad_df = self.valid_df.copy()
        bad_df.loc[bad_df.index[0], "pm25_observed"] = False
        bad_df.loc[bad_df.index[0], "pm25"] = 0.0
        with self.assertRaises(SchemaValidationError):
            validate_processed_data(bad_df)

    def test_rejects_observed_flag_true_when_pm25_is_nan(self) -> None:
        bad_df = self.valid_df.copy()
        bad_df.loc[bad_df.index[0], "pm25_observed"] = True
        bad_df.loc[bad_df.index[0], "pm25"] = np.nan
        with self.assertRaises(SchemaValidationError):
            validate_processed_data(bad_df)

    def test_rejects_duplicate_sensor_timestamp(self) -> None:
        bad_df = pd.concat([self.valid_df, self.valid_df.iloc[[0]]], ignore_index=True)
        original_len = len(bad_df)
        with self.assertRaises(SchemaValidationError):
            validate_processed_data(bad_df)
        # Validator must never silently remove records
        self.assertEqual(len(bad_df), original_len)

    def test_preserves_leading_zero_identifier_formatting(self) -> None:
        df = self.valid_df.iloc[:4].copy()
        df["sensor_id"] = pd.Series(["00123"] * 4, dtype="string")
        df["aqms_id"] = pd.Series(["0045"] * 4, dtype="string")

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "leading_zeros.csv"
            save_synthetic_dataset(df, csv_path)
            loaded = load_processed_data(str(csv_path))

        self.assertTrue((loaded["sensor_id"] == "00123").all())
        self.assertTrue((loaded["aqms_id"] == "0045").all())
        self.assertTrue(pd.api.types.is_string_dtype(loaded["sensor_id"]))
        self.assertTrue(pd.api.types.is_string_dtype(loaded["aqms_id"]))


class TestStageAwareValidation(unittest.TestCase):
    """Tests for raw, masked, and imputed stage validation and pm25_observed preservation."""

    def setUp(self) -> None:
        # Use a full 90-day slice of one sensor so both observed and missing PM2.5 rows exist.
        full_df = generate_synthetic_dataset(load_config(), seed=42)
        self.raw_df = full_df[full_df["sensor_id"] == "PA_SYN_01"].copy().reset_index(drop=True)
        self.assertTrue(self.raw_df["pm25_observed"].any())
        self.assertTrue((~self.raw_df["pm25_observed"]).any())

    def test_artificial_masking_preserves_pm25_observed_and_passes_masked_stage(self) -> None:
        masked_df = self.raw_df.copy()
        observed_indices = masked_df.index[masked_df["pm25_observed"]].tolist()
        target_idx = observed_indices[:10]

        # Artificial masking sets PM2.5 to NaN without modifying pm25_observed.
        masked_df.loc[target_idx, "pm25"] = np.nan

        # Original observation indicator must remain unchanged (True for masked rows, False for originally missing).
        pd.testing.assert_series_equal(masked_df["pm25_observed"], self.raw_df["pm25_observed"])
        self.assertTrue(masked_df.loc[target_idx, "pm25_observed"].all())
        self.assertTrue(masked_df.loc[target_idx, "pm25"].isna().all())

        # Raw stage must still reject masked observations, while masked stage accepts them.
        with self.assertRaises(SchemaValidationError):
            validate_processed_data(masked_df, stage="raw")
        validate_processed_data(masked_df, stage="masked")
        validate_processed_data(masked_df, stage="imputed")

    def test_masked_stage_still_rejects_filled_originally_missing_values(self) -> None:
        bad_masked_df = self.raw_df.copy()
        missing_idx = bad_masked_df.index[~bad_masked_df["pm25_observed"]][0]
        bad_masked_df.loc[missing_idx, "pm25"] = 12.5

        with self.assertRaises(SchemaValidationError):
            validate_processed_data(bad_masked_df, stage="masked")

    def test_imputation_preserves_pm25_observed_and_passes_imputed_stage(self) -> None:
        masked_df = self.raw_df.copy()
        observed_indices = masked_df.index[masked_df["pm25_observed"]].tolist()
        originally_missing_indices = masked_df.index[~masked_df["pm25_observed"]].tolist()
        masked_target_idx = observed_indices[:5]

        # Step 1: Artificial masking on originally observed values.
        masked_df.loc[masked_target_idx, "pm25"] = np.nan

        # Step 2: Simulated imputation fills both artificially masked and originally missing PM2.5
        # without overwriting pm25_observed.
        imputed_df = masked_df.copy()
        imputed_df.loc[masked_target_idx, "pm25"] = 11.4
        imputed_df.loc[originally_missing_indices, "pm25"] = 10.8

        # pm25_observed must remain identical to the raw original observation indicator.
        pd.testing.assert_series_equal(imputed_df["pm25_observed"], self.raw_df["pm25_observed"])
        self.assertFalse(imputed_df.loc[originally_missing_indices, "pm25_observed"].any())
        self.assertTrue(imputed_df.loc[masked_target_idx, "pm25_observed"].all())

        # Raw and masked stages reject imputed values on originally missing rows; imputed stage passes.
        with self.assertRaises(SchemaValidationError):
            validate_processed_data(imputed_df, stage="raw")
        with self.assertRaises(SchemaValidationError):
            validate_processed_data(imputed_df, stage="masked")
        validate_processed_data(imputed_df, stage="imputed")

    def test_imputed_stage_still_enforces_unrelated_schema_and_bound_checks(self) -> None:
        bad_imputed_df = self.raw_df.copy()
        missing_idx = bad_imputed_df.index[~bad_imputed_df["pm25_observed"]][0]
        bad_imputed_df.loc[missing_idx, "pm25"] = -1.0

        with self.assertRaises(SchemaValidationError):
            validate_processed_data(bad_imputed_df, stage="imputed")

    def test_load_processed_data_supports_stage_parameter(self) -> None:
        masked_df = self.raw_df.copy()
        obs_idx = masked_df.index[masked_df["pm25_observed"]][:3]
        masked_df.loc[obs_idx, "pm25"] = np.nan

        imputed_df = masked_df.copy()
        missing_idx = imputed_df.index[~imputed_df["pm25_observed"]]
        imputed_df.loc[obs_idx, "pm25"] = 9.5
        imputed_df.loc[missing_idx, "pm25"] = 8.7

        with tempfile.TemporaryDirectory() as tmpdir:
            masked_path = Path(tmpdir) / "masked.csv"
            imputed_path = Path(tmpdir) / "imputed.csv"
            masked_df.to_csv(masked_path, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
            imputed_df.to_csv(imputed_path, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")

            with self.assertRaises(SchemaValidationError):
                load_processed_data(str(masked_path), stage="raw")
            loaded_masked = load_processed_data(str(masked_path), stage="masked")
            pd.testing.assert_frame_equal(loaded_masked, masked_df)

            with self.assertRaises(SchemaValidationError):
                load_processed_data(str(imputed_path), stage="masked")
            loaded_imputed = load_processed_data(str(imputed_path), stage="imputed")
            pd.testing.assert_frame_equal(loaded_imputed, imputed_df)

    def test_rejects_invalid_validation_stage(self) -> None:
        with self.assertRaises(SchemaValidationError):
            validate_processed_data(self.raw_df, stage="unknown")  # type: ignore[arg-type]

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "raw.csv"
            self.raw_df.to_csv(csv_path, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
            with self.assertRaises(SchemaValidationError):
                load_processed_data(str(csv_path), validate=False, stage="unknown")  # type: ignore[arg-type]

    def test_allow_extra_columns_does_not_weaken_canonical_checks(self) -> None:
        df_with_extra = self.raw_df.copy()
        df_with_extra["extra_flag"] = "mask_A"
        validate_processed_data(df_with_extra, stage="raw", allow_extra_columns=True)

        bad_extra = df_with_extra.copy()
        obs_idx = bad_extra.index[bad_extra["pm25_observed"]][0]
        bad_extra.loc[obs_idx, "pm25"] = -5.0
        with self.assertRaises(SchemaValidationError):
            validate_processed_data(bad_extra, stage="imputed", allow_extra_columns=True)

    def test_validation_and_coverage_do_not_mutate_input(self) -> None:
        snapshot = self.raw_df.copy(deep=True)
        validate_processed_data(self.raw_df, stage="raw")
        _ = summarize_coverage(self.raw_df, stage="raw")
        pd.testing.assert_frame_equal(self.raw_df, snapshot)

    def test_summarize_coverage_distinguishes_original_and_current_missingness(self) -> None:
        raw_summary = summarize_coverage(self.raw_df, stage="raw").iloc[0]
        orig_obs = int(raw_summary["observed_pm25_rows"])
        orig_miss = int(raw_summary["missing_pm25_rows"])
        orig_cov = float(raw_summary["pm25_coverage_pct"])
        self.assertEqual(int(raw_summary["current_non_null_pm25_rows"]), orig_obs)
        self.assertEqual(int(raw_summary["current_missing_pm25_rows"]), orig_miss)
        self.assertEqual(float(raw_summary["current_pm25_availability_pct"]), orig_cov)
        self.assertEqual(int(raw_summary["originally_observed_but_currently_missing_rows"]), 0)
        self.assertEqual(int(raw_summary["artificially_masked_rows"]), 0)
        self.assertEqual(int(raw_summary["imputed_originally_missing_rows"]), 0)

        # Mask 12 originally observed values -> original coverage must remain unchanged.
        masked_df = self.raw_df.copy()
        obs_idx = masked_df.index[masked_df["pm25_observed"]][:12]
        masked_df.loc[obs_idx, "pm25"] = np.nan

        masked_summary = summarize_coverage(masked_df, stage="masked").iloc[0]
        self.assertEqual(int(masked_summary["observed_pm25_rows"]), orig_obs)
        self.assertEqual(int(masked_summary["missing_pm25_rows"]), orig_miss)
        self.assertEqual(float(masked_summary["pm25_coverage_pct"]), orig_cov)
        self.assertEqual(int(masked_summary["originally_observed_but_currently_missing_rows"]), 12)
        self.assertEqual(int(masked_summary["artificially_masked_rows"]), 12)
        self.assertEqual(int(masked_summary["current_non_null_pm25_rows"]), orig_obs - 12)
        self.assertEqual(int(masked_summary["current_missing_pm25_rows"]), orig_miss + 12)
        self.assertEqual(int(masked_summary["imputed_originally_missing_rows"]), 0)

        # Partially impute: fill 8 of 12 masked rows and 10 of originally missing rows,
        # leaving 4 originally observed rows still missing (residual missingness).
        imputed_df = masked_df.copy()
        orig_missing_idx = imputed_df.index[~imputed_df["pm25_observed"]]
        imputed_df.loc[obs_idx[:8], "pm25"] = 10.5
        imputed_df.loc[orig_missing_idx[:10], "pm25"] = 9.5

        imputed_summary = summarize_coverage(imputed_df, stage="imputed").iloc[0]
        self.assertEqual(int(imputed_summary["observed_pm25_rows"]), orig_obs)
        self.assertEqual(int(imputed_summary["missing_pm25_rows"]), orig_miss)
        self.assertEqual(float(imputed_summary["pm25_coverage_pct"]), orig_cov)
        self.assertEqual(int(imputed_summary["imputed_originally_missing_rows"]), 10)
        self.assertEqual(int(imputed_summary["originally_observed_but_currently_missing_rows"]), 4)
        self.assertEqual(int(imputed_summary["current_non_null_pm25_rows"]), orig_obs - 4 + 10)
        self.assertEqual(int(imputed_summary["current_missing_pm25_rows"]), 4 + (orig_miss - 10))
        # Must not mislabel residual missing values in imputed stage as artificial masking.
        self.assertIsNone(imputed_summary["artificially_masked_rows"])


if __name__ == "__main__":
    unittest.main()
