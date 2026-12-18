"""Unit tests for Friedman, Wilcoxon, Nemenyi, and bootstrap CI utilities."""

from __future__ import annotations

import unittest

import pandas as pd

from src.evaluation.statistics import (
    bootstrap_mean_ci,
    friedman_test_with_effect_size,
    nemenyi_posthoc,
    wilcoxon_posthoc,
)


class TestStatisticalAnalysis(unittest.TestCase):
    def test_friedman_wilcoxon_and_nemenyi(self) -> None:
        # Clear ordering: kriging < knn < mean < none across 6 blocks
        df = pd.DataFrame(
            {
                "none": [10.0, 10.5, 9.8, 11.2, 10.1, 10.4],
                "mean": [8.5, 8.8, 8.2, 9.0, 8.6, 8.9],
                "knn": [7.0, 7.2, 6.8, 7.5, 7.1, 7.3],
                "kriging": [5.0, 5.1, 4.9, 5.3, 5.0, 5.2],
            }
        )
        res = friedman_test_with_effect_size(df)
        self.assertLess(res["p_value"], 0.01)
        self.assertAlmostEqual(res["kendall_w"], 1.0)
        self.assertAlmostEqual(res["average_ranks"]["kriging"], 1.0)

        w_df = wilcoxon_posthoc(df, baseline_col="none")
        self.assertEqual(len(w_df), 3)
        self.assertIn("p_holm", w_df.columns)
        self.assertTrue((w_df["p_raw"] < 0.05).all())

        n_df = nemenyi_posthoc(df, baseline_col="none")
        self.assertEqual(len(n_df), 3)
        self.assertTrue(bool(n_df.loc[n_df["method_b"] == "kriging", "significant_at_alpha"].iloc[0]))

        mean, lo, hi = bootstrap_mean_ci(df["kriging"], seed=42)
        self.assertTrue(lo <= mean <= hi)
