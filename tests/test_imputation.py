"""Unit and integration tests for Member 2 imputation strategies."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import load_config
from src.common.schema import load_processed_data, validate_processed_data
from src.missingness.imputation import (
    compute_imputation_diagnostics,
    impute_pm25,
    impute_pm25_with_diagnostics,
    run_synthetic_integration,
)
from src.missingness.knn import haversine_distance_km
from src.missingness.kriging import evaluate_variogram
from src.missingness.masks import apply_missing_mask, generate_missing_mask


def _build_mini_panel(
    *,
    n_sensors: int = 4,
    pm25_matrix: list[list[float]] | None = None,
) -> pd.DataFrame:
    """Build a small valid masked canonical DataFrame for deterministic algorithm tests."""
    timestamps = pd.date_range("2023-06-01T00:00:00Z", periods=2, freq="1h")
    coords = [
        (53.50, -113.50),
        (53.51, -113.50),
        (53.53, -113.52),
        (53.60, -113.60),
    ]
    if pm25_matrix is None:
        # ts0: all 4 sensors observed; ts1: sensor 0 missing (50% threshold test)
        pm25_matrix = [
            [10.0, 12.0, 14.0, 20.0],
            [np.nan, 20.0, 30.0, 40.0],
        ]

    rows: list[dict[str, object]] = []
    for t_idx, ts in enumerate(timestamps):
        for s_idx in range(n_sensors):
            val = pm25_matrix[t_idx][s_idx]
            lat, lon = coords[s_idx]
            rows.append(
                {
                    "timestamp": ts,
                    "sensor_id": f"S{s_idx + 1}",
                    "aqms_id": "A1",
                    "pm25": val,
                    "temperature_c": 15.0,
                    "relative_humidity_pct": 50.0,
                    "wind_speed_mps": 3.0,
                    "wind_direction_deg": 180.0,
                    "latitude": lat,
                    "longitude": lon,
                    "altitude_m": 660.0,
                    "pm25_observed": bool(not np.isnan(val) or (t_idx == 1 and s_idx == 0)),
                }
            )
    df = pd.DataFrame(rows)
    df["sensor_id"] = df["sensor_id"].astype("string")
    df["aqms_id"] = df["aqms_id"].astype("string")
    df["pm25_observed"] = df["pm25_observed"].astype(bool)
    validate_processed_data(df, stage="masked")
    return df


class TestImputationAlgorithms(unittest.TestCase):
    """Unit tests for no-imputation, mean, KNN, and Kriging."""

    def setUp(self) -> None:
        self.cfg = load_config()

    def test_no_imputation_baseline_deletion_policies(self) -> None:
        df = _build_mini_panel()
        out_drop = impute_pm25(df, "none", self.cfg)
        self.assertEqual(len(out_drop), 7)
        self.assertFalse(out_drop["pm25"].isna().any())

        cfg_keep = load_config()
        cfg_keep["missingness"]["imputation"]["none"]["deletion_policy"] = "keep_na"
        out_keep = impute_pm25(df, "none", cfg_keep)
        self.assertEqual(len(out_keep), 8)
        self.assertEqual(int(out_keep["pm25"].isna().sum()), 1)

        cfg_feat = load_config()
        cfg_feat["missingness"]["imputation"]["none"]["deletion_policy"] = "drop_any_feature_na_rows"
        df_feat = df.copy()
        df_feat.loc[df_feat.index[0], "wind_speed_mps"] = np.nan
        out_feat, meta_feat = impute_pm25_with_diagnostics(df_feat, "none", cfg_feat)
        self.assertEqual(len(out_feat), 6)
        self.assertEqual(meta_feat["rows_removed"], 2)

    def test_mean_imputation_50pct_threshold_and_edge_cases(self) -> None:
        # Exactly 50% (2 of 4 sensors) present at ts1 -> MUST impute with mean(20, 30) = 25.0
        # Also mark S4 as originally missing (pm25_observed=False) to verify both are imputed consistently.
        df_half = _build_mini_panel(
            pm25_matrix=[
                [10.0, 12.0, 14.0, 20.0],
                [np.nan, 20.0, 30.0, np.nan],
            ]
        )
        s4_ts1 = (df_half["sensor_id"] == "S4") & (df_half["timestamp"] == df_half["timestamp"].max())
        df_half.loc[s4_ts1, "pm25_observed"] = False

        snapshot = df_half.copy(deep=True)
        out_half, meta_half = impute_pm25_with_diagnostics(df_half, "mean", self.cfg)
        pd.testing.assert_frame_equal(df_half, snapshot)  # Input not mutated
        self.assertEqual(meta_half["imputed_count"], 2)
        self.assertAlmostEqual(
            float(out_half.loc[(out_half["sensor_id"] == "S1") & (out_half["timestamp"] == df_half["timestamp"].max()), "pm25"].iloc[0]),
            25.0,
        )
        self.assertAlmostEqual(float(out_half.loc[s4_ts1, "pm25"].iloc[0]), 25.0)
        self.assertFalse(bool(out_half.loc[s4_ts1, "pm25_observed"].iloc[0]))

        # Only 1 of 4 sensors present at ts1 (25% < 50%) -> must remain NaN
        df_sparse = _build_mini_panel(
            pm25_matrix=[
                [10.0, 12.0, 14.0, 20.0],
                [np.nan, 20.0, np.nan, np.nan],
            ]
        )
        out_sparse, meta_sparse = impute_pm25_with_diagnostics(df_sparse, "mean", self.cfg)
        self.assertEqual(meta_sparse["imputed_count"], 0)
        self.assertEqual(meta_sparse["skipped_below_threshold"], 3)
        self.assertEqual(int(out_sparse["pm25"].isna().sum()), 3)

    def test_knn_haversine_distance_weighting_and_insufficient_neighbors(self) -> None:
        # Edmonton to Calgary ~280.6 km
        d_edm_cal = haversine_distance_km(53.5461, -113.4938, 51.0447, -114.0719)
        self.assertAlmostEqual(float(d_edm_cal), 280.6, delta=2.0)

        # Zero distance (exact co-located sensors) + tie handling
        df_zero = _build_mini_panel(
            pm25_matrix=[
                [10.0, 12.0, 14.0, 20.0],
                [np.nan, 22.0, 30.0, 40.0],
            ]
        )
        df_zero.loc[df_zero["sensor_id"] == "S2", "latitude"] = 53.50
        df_zero.loc[df_zero["sensor_id"] == "S2", "longitude"] = -113.50
        out_zero = impute_pm25(df_zero, "knn", self.cfg)
        est_zero = float(out_zero.loc[(out_zero["sensor_id"] == "S1") & (out_zero["timestamp"] == df_zero["timestamp"].max()), "pm25"].iloc[0])
        self.assertAlmostEqual(est_zero, 22.0, places=6)

        df = _build_mini_panel()
        out, meta = impute_pm25_with_diagnostics(df, "knn", self.cfg)
        self.assertEqual(meta["imputed_count"], 1)
        est = float(out.loc[(out["sensor_id"] == "S1") & (out["timestamp"] == df["timestamp"].max()), "pm25"].iloc[0])
        self.assertGreater(est, 20.0)
        self.assertLess(est, 30.0)

        # Insufficient neighbors (< min_neighbors) leaves NaN
        cfg_strict = load_config()
        cfg_strict["missingness"]["imputation"]["knn"]["min_neighbors"] = 3
        df_sparse = _build_mini_panel(
            pm25_matrix=[
                [10.0, 12.0, 14.0, 20.0],
                [np.nan, 20.0, 30.0, np.nan],
            ]
        )
        out_strict, meta_strict = impute_pm25_with_diagnostics(df_sparse, "knn", cfg_strict)
        self.assertEqual(meta_strict["imputed_count"], 0)
        self.assertEqual(meta_strict["skipped_insufficient_neighbors"], 2)

    def test_kriging_variogram_duplicate_coords_singular_and_no_future_leak(self) -> None:
        gamma = evaluate_variogram(np.array([0.0, 5.0, 20.0]), 0.1, 0.9, 10.0, "spherical")
        self.assertEqual(gamma[0], 0.0)
        self.assertLess(gamma[1], 1.0)
        self.assertAlmostEqual(gamma[2], 1.0)

        # Duplicate coordinates with regularization=0.0 (singular covariance matrix) must still solve safely
        df_dup = _build_mini_panel(
            pm25_matrix=[
                [15.0, 15.0, 15.0, 15.0],
                [np.nan, 15.0, 15.0, 15.0],
            ]
        )
        df_dup.loc[df_dup["sensor_id"] == "S3", "latitude"] = 53.51
        df_dup.loc[df_dup["sensor_id"] == "S3", "longitude"] = -113.50
        cfg_sing = load_config()
        cfg_sing["missingness"]["imputation"]["kriging"]["regularization"] = 0.0
        out_dup = impute_pm25(df_dup, "kriging", cfg_sing)
        est_dup = float(out_dup.loc[(out_dup["sensor_id"] == "S1") & (out_dup["timestamp"] == df_dup["timestamp"].max()), "pm25"].iloc[0])
        self.assertAlmostEqual(est_dup, 15.0, places=3)

        # Per-timestamp OLS must have zero dependence on future timestamps
        df_t = _build_mini_panel(
            pm25_matrix=[
                [np.nan, 12.0, 18.0, 24.0],
                [50.0, 100.0, 150.0, 200.0],
            ]
        )
        df_t_future_changed = df_t.copy()
        df_t_future_changed.loc[df_t_future_changed["timestamp"] == df_t["timestamp"].max(), "pm25"] = 999.0
        cfg_pt = load_config()
        cfg_pt["missingness"]["imputation"]["kriging"]["variogram_fitting"] = "per_timestamp_ols"
        out_a = impute_pm25(df_t, "kriging", cfg_pt)
        out_b = impute_pm25(df_t_future_changed, "kriging", cfg_pt)
        t0 = df_t["timestamp"].min()
        self.assertAlmostEqual(
            float(out_a.loc[(out_a["sensor_id"] == "S1") & (out_a["timestamp"] == t0), "pm25"].iloc[0]),
            float(out_b.loc[(out_b["sensor_id"] == "S1") & (out_b["timestamp"] == t0), "pm25"].iloc[0]),
            places=6,
        )

        # Fewer than min_observations (3) at ts1 -> leaves NaN
        df_few = _build_mini_panel(
            pm25_matrix=[
                [10.0, 12.0, 14.0, 20.0],
                [np.nan, 20.0, 30.0, np.nan],
            ]
        )
        out_few, meta_few = impute_pm25_with_diagnostics(df_few, "kriging", self.cfg)
        self.assertEqual(meta_few["imputed_count"], 0)
        self.assertEqual(meta_few["skipped_insufficient_observations"], 2)

    def test_kriging_per_timestamp_never_uses_pooled_fallback(self) -> None:
        cfg = load_config()
        cfg["missingness"]["imputation"]["kriging"]["variogram_fitting"] = "per_timestamp_ols"
        cfg["missingness"]["imputation"]["kriging"]["min_observations"] = 2

        df_a = _build_mini_panel(
            pm25_matrix=[
                [np.nan, 12.0, 18.0, np.nan],  # only 2 observed at t0
                [50.0, 100.0, 150.0, 200.0],
            ]
        )
        df_b = df_a.copy()
        df_b.loc[df_b["timestamp"] == df_a["timestamp"].max(), "pm25"] = 999.0

        out_a = impute_pm25(df_a, "kriging", cfg)
        out_b = impute_pm25(df_b, "kriging", cfg)

        t0 = df_a["timestamp"].min()
        pd.testing.assert_series_equal(
            out_a.loc[out_a["timestamp"] == t0, "pm25"].reset_index(drop=True),
            out_b.loc[out_b["timestamp"] == t0, "pm25"].reset_index(drop=True),
        )


class TestSyntheticMissingnessIntegration(unittest.TestCase):
    """Integration tests across all 3 availability levels and 4 imputation conditions."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_config()
        cls.raw_df = load_processed_data(
            cls.cfg["data"]["synthetic"]["output_path"],
            timezone=cls.cfg["data"]["timezone"],
            stage="raw",
        )

    def test_identical_seeds_produce_identical_imputed_outputs(self) -> None:
        m1 = generate_missing_mask(self.raw_df, availability=0.6, seed=42, config=self.cfg)
        m2 = generate_missing_mask(self.raw_df, availability=0.6, seed=42, config=self.cfg)
        masked1 = apply_missing_mask(self.raw_df, m1)
        masked2 = apply_missing_mask(self.raw_df, m2)

        for method in ("none", "mean", "knn", "kriging"):
            imp1 = impute_pm25(masked1, method, self.cfg)
            imp2 = impute_pm25(masked2, method, self.cfg)
            pd.testing.assert_frame_equal(imp1, imp2)
    def test_imputation_never_changes_observed_values(self) -> None:
        """Cells that survive masking must come out of imputation exactly unchanged."""
        key = ["sensor_id", "timestamp"]

        for availability in (0.9, 0.6, 0.3):
            mask = generate_missing_mask(
                self.raw_df, availability=availability, seed=42, config=self.cfg
            )
            masked = apply_missing_mask(self.raw_df, mask)
            masked_idx = masked.set_index(key)

            # Cells the mask did NOT hide and that were really observed
            kept_idx = masked_idx.index[
                masked_idx["pm25"].notna() & masked_idx["pm25_observed"]
            ]
            self.assertGreater(len(kept_idx), 0)

            for method in ("none", "mean", "knn", "kriging"):
                with self.subTest(availability=availability, method=method):
                    out = impute_pm25(masked, method, self.cfg)
                    out_idx = out.set_index(key)

                    # No kept observation may be dropped or lost
                    self.assertTrue(kept_idx.isin(out_idx.index).all())

                    # Rule A: kept pm25 values are bit-for-bit identical
                    np.testing.assert_array_equal(
                        out_idx.loc[kept_idx, "pm25"].to_numpy(),
                        masked_idx.loc[kept_idx, "pm25"].to_numpy(),
                    )

                    # Rule B: pm25_observed is unchanged on every surviving row
                    common = masked_idx.index.intersection(out_idx.index)
                    np.testing.assert_array_equal(
                        out_idx.loc[common, "pm25_observed"].to_numpy(),
                        masked_idx.loc[common, "pm25_observed"].to_numpy(),
                    )        

    def test_full_synthetic_matrix_12_conditions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "diag.json"
            results, dest = run_synthetic_integration(self.cfg, output_path=out_json)
            self.assertTrue(dest.exists())
            self.assertEqual(len(results), 12)


if __name__ == "__main__":
    unittest.main()
