"""Unit tests for Member 2 missingness simulation and mask validation."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.common.config import load_config
from src.common.schema import SchemaValidationError, load_processed_data, validate_processed_data
from src.missingness.masks import (
    MaskValidationError,
    apply_missing_mask,
    generate_missing_mask,
    summarize_mask,
)


class TestMissingnessMasks(unittest.TestCase):
    """Tests for deterministic mask generation, availability levels, and alignment."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_config()
        cls.raw_df = load_processed_data(
            cls.cfg["data"]["synthetic"]["output_path"],
            timezone=cls.cfg["data"]["timezone"],
            stage="raw",
        )

    def test_deterministic_mask_generation_and_seed_sensitivity(self) -> None:
        m1 = generate_missing_mask(self.raw_df, availability=0.9, seed=42, config=self.cfg)
        m2 = generate_missing_mask(self.raw_df, availability=0.9, seed=42, config=self.cfg)
        m3 = generate_missing_mask(self.raw_df, availability=0.9, seed=99, config=self.cfg)

        pd.testing.assert_frame_equal(m1, m2)
        self.assertFalse(m1["artificially_masked"].equals(m3["artificially_masked"]))

    def test_all_three_availability_levels_and_originally_missing_preserved(self) -> None:
        orig_missing = ~self.raw_df["pm25_observed"].to_numpy(dtype=bool)
        orig_obs = self.raw_df["pm25_observed"].to_numpy(dtype=bool)

        for avail in (0.9, 0.6, 0.3):
            mask = generate_missing_mask(self.raw_df, availability=avail, seed=42, config=self.cfg)
            summary = summarize_mask(self.raw_df, mask)

            # Originally missing rows must NEVER be artificially masked
            self.assertFalse(mask["artificially_masked"].to_numpy(dtype=bool)[orig_missing].any())

            # Achieved observed availability must closely match target availability
            self.assertAlmostEqual(summary["achieved_observed_availability"], avail, delta=0.005)
            self.assertGreater(summary["artificially_masked_count"], 0)

            masked_df = apply_missing_mask(self.raw_df, mask)
            # pm25_observed must remain strictly immutable
            pd.testing.assert_series_equal(masked_df["pm25_observed"], self.raw_df["pm25_observed"])

            # Unmasked originally observed rows must retain exact original PM2.5 values
            unmasked_obs = orig_obs & (~mask["artificially_masked"].to_numpy(dtype=bool))
            pd.testing.assert_series_equal(
                masked_df.loc[unmasked_obs, "pm25"],
                self.raw_df.loc[unmasked_obs, "pm25"],
            )

            # Stage-aware validation: raw rejects, masked passes
            with self.assertRaises(SchemaValidationError):
                validate_processed_data(masked_df, stage="raw")
            validate_processed_data(masked_df, stage="masked")

    def test_overall_dataset_availability_mode_and_block_pattern(self) -> None:
        cfg_overall = load_config()
        cfg_overall["missingness"]["masking"]["availability_target_mode"] = "overall_dataset"
        cfg_overall["missingness"]["masking"]["pattern"] = "block"

        mask = generate_missing_mask(self.raw_df, availability=0.6, seed=7, config=cfg_overall)
        summary = summarize_mask(self.raw_df, mask)
        self.assertAlmostEqual(summary["achieved_overall_availability"], 0.6, delta=0.01)

    def test_mask_alignment_and_invalid_mask_rejection(self) -> None:
        mask = generate_missing_mask(self.raw_df, availability=0.9, seed=42, config=self.cfg)

        # Mismatched index
        bad_idx_mask = mask.copy()
        bad_idx_mask.index = bad_idx_mask.index + 1
        with self.assertRaises(MaskValidationError):
            apply_missing_mask(self.raw_df, bad_idx_mask)

        # Mismatched sensor_id
        bad_sid_mask = mask.copy()
        bad_sid_mask.iloc[0, bad_sid_mask.columns.get_loc("sensor_id")] = "WRONG_SENSOR"
        with self.assertRaises(MaskValidationError):
            apply_missing_mask(self.raw_df, bad_sid_mask)

        # Masking an originally missing row must be rejected
        bad_target_mask = mask.copy()
        orig_miss_idx = self.raw_df.index[~self.raw_df["pm25_observed"]][0]
        bad_target_mask.loc[orig_miss_idx, "artificially_masked"] = True
        with self.assertRaises(MaskValidationError):
            apply_missing_mask(self.raw_df, bad_target_mask)

    def test_availability_metrics_distinguished_and_input_immutable(self) -> None:
        snapshot = self.raw_df.copy(deep=True)
        mask = generate_missing_mask(self.raw_df, availability=0.6, seed=42, config=self.cfg)
        _ = apply_missing_mask(self.raw_df, mask)
        summary = summarize_mask(self.raw_df, mask)

        # Input raw DataFrame must never be mutated
        pd.testing.assert_frame_equal(self.raw_df, snapshot)

        # Original availability > achieved overall availability < achieved observed availability (at 0.6)
        self.assertGreater(summary["original_availability"], 0.9)
        self.assertAlmostEqual(summary["achieved_observed_availability"], 0.6, delta=0.005)
        self.assertLess(summary["achieved_overall_availability"], summary["achieved_observed_availability"])
        self.assertAlmostEqual(
            summary["achieved_overall_availability"],
            summary["original_availability"] * summary["achieved_observed_availability"],
            delta=0.002,
        )


if __name__ == "__main__":
    unittest.main()
