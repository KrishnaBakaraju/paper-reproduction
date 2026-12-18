"""Unit tests for Stage 3 circular wind imputation and runner reliability."""

from __future__ import annotations

import copy
import unittest

import numpy as np
import pandas as pd

from src.common.config import load_config
from src.evaluation.metrics import fit_duan_smearing_factor, forward_log_transform, inverse_log_duan
from src.experiments.protocol import impute_meteorology_leakage_safe, split_chronological


class TestCircularWindAndLeakageSafeMeteo(unittest.TestCase):
    def test_circular_wind_mean_wraps_around_360_without_arithmetic_artifact(self) -> None:
        ts = pd.to_datetime(["2023-01-01T00:00:00Z", "2023-01-01T00:00:00Z", "2023-01-01T00:00:00Z"], utc=True)
        df = pd.DataFrame(
            {
                "timestamp": ts,
                "sensor_id": pd.Series(["27709", "52583", "24481"], dtype="string"),
                "temperature_c": [1.0, 3.0, np.nan],
                "relative_humidity_pct": [50.0, 60.0, np.nan],
                "wind_speed_mps": [2.0, 4.0, np.nan],
                "wind_direction_deg": [350.0, 10.0, np.nan],
            }
        )
        out = impute_meteorology_leakage_safe(df)
        wdr_imp = float(out.loc[2, "wind_direction_deg"])
        # Circular mean of 350 and 10 degrees is 0 (or 360), NOT 180!
        self.assertTrue(wdr_imp < 1.0 or wdr_imp > 359.0)
        self.assertAlmostEqual(float(out.loc[2, "wind_speed_mps"]), 3.0)
        self.assertAlmostEqual(float(out.loc[2, "temperature_c"]), 2.0)

    def test_train_only_fallback_prevents_test_to_train_leakage(self) -> None:
        ts = pd.date_range("2023-01-01T00:00:00Z", periods=10, freq="1h", tz="UTC")
        df = pd.DataFrame(
            {
                "timestamp": ts,
                "sensor_id": pd.Series(["27709"] * 10, dtype="string"),
                "temperature_c": [10.0, 10.0, 10.0, np.nan, 10.0, 10.0, 10.0, 10.0, 500.0, 500.0],
                "relative_humidity_pct": [50.0] * 10,
                "wind_speed_mps": [2.0] * 10,
                "wind_direction_deg": [90.0] * 10,
            }
        )
        splits = split_chronological(df, load_config())
        out = impute_meteorology_leakage_safe(df, split_series=splits)
        # Missing train row (idx 3) must use train median (10.0), never test value (500.0)
        self.assertAlmostEqual(float(out.loc[3, "temperature_c"]), 10.0)

    def test_log_duan_numerical_stability_and_non_positive_rejection(self) -> None:
        with self.assertRaises(ValueError):
            forward_log_transform(np.array([-2.0, 1.0]), offset=1.0)
        y = np.array([0.0, 5.0, 20.0, 100.0])
        z = forward_log_transform(y, offset=1.0)
        smear = fit_duan_smearing_factor(z, z)
        inv = inverse_log_duan(z, smearing_factor=smear, offset=1.0)
        np.testing.assert_allclose(inv, y)
        # Extreme extrapolated log prediction remains finite at realistic log magnitudes
        extreme = inverse_log_duan(np.array([16.0]), smearing_factor=2.0, offset=1.0)
        self.assertTrue(np.isfinite(extreme).all())
        self.assertGreater(float(extreme[0]), 1e6)
