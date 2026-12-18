"""Aggregate experiment results, common-target re-evaluation, stats, and figures (Stage 4)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.config import get_project_root, load_config
from src.data.canonicalize import load_canonical_research_dataset
from src.evaluation.metrics import align_and_filter_predictions, compute_metrics
from src.evaluation.statistics import (
    bootstrap_mean_ci,
    friedman_test_with_effect_size,
    nemenyi_posthoc,
    wilcoxon_posthoc,
)


def _save_bar_metric(df: pd.DataFrame, metric: str, out_path: Path, title: str) -> None:
    pivot = df.pivot_table(index="model", columns="imputation", values=metric, aggfunc="mean")
    ax = pivot.plot(kind="bar", figsize=(9, 5))
    ax.set_title(title)
    ax.set_ylabel(metric)
    ax.set_xlabel("Model")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def _save_availability_curve(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for model, grp in df.groupby("model"):
        agg = grp.groupby("availability")["RMSE"].mean().sort_index()
        ax.plot(agg.index * 100, agg.values, marker="o", label=str(model))
    ax.set_title("Mean RMSE vs. Data Availability by Model (Condition-Specific n)")
    ax.set_xlabel("Data Availability (%)")
    ax.set_ylabel("RMSE (µg/m³)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _save_imputation_curve(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for imp, grp in df.groupby("imputation"):
        agg = grp.groupby("availability")["RMSE"].mean().sort_index()
        ax.plot(agg.index * 100, agg.values, marker="s", label=str(imp))
    ax.set_title("Mean RMSE vs. Data Availability by Imputation (Condition-Specific n)")
    ax.set_xlabel("Data Availability (%)")
    ax.set_ylabel("RMSE (µg/m³)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _save_model_boxplot(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    models = sorted(df["model"].unique())
    data = [df.loc[df["model"] == m, "RMSE"].dropna().to_numpy() for m in models]
    ax.boxplot(data, tick_labels=models)
    ax.set_title("RMSE Distribution Across Non-Empty Conditions by Model")
    ax.set_ylabel("RMSE (µg/m³)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _save_stat_rank_plot(avg_ranks: dict[str, float], cd: float, out_path: Path, title: str) -> None:
    items = sorted(avg_ranks.items(), key=lambda kv: kv[1])
    names = [k for k, _ in items]
    ranks = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    y_pos = np.arange(len(names))
    ax.barh(y_pos, ranks, color="#4C72B0")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel(f"Average Rank (Lower = Better; Nemenyi CD = {cd:.2f})")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _save_qc_plot(qc_comp: pd.DataFrame, out_path: Path) -> None:
    if qc_comp.empty:
        return
    plot_df = qc_comp[["model", "raw_pop_rmse", "raw_model_on_qc_pop_rmse", "common_qc_rmse"]].set_index("model")
    plot_df.columns = ["Raw Model / Raw Pop", "Raw Model / QC Pop", "QC Model / Common Pop"]
    ax = plot_df.plot(kind="bar", figsize=(9, 5))
    ax.set_title("PM2.5 QC 3-Population Decomposition (90% Mean Imputation)")
    ax.set_ylabel("RMSE (µg/m³)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def compute_sensor_wise_metrics(predictions_dir: Path, raw_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-sensor RMSE, MAE, R2 across all saved primary prediction CSVs."""
    rows: list[dict[str, Any]] = []
    for pred_file in sorted(predictions_dir.glob("*.csv")):
        df = pd.read_csv(pred_file, dtype={"sensor_id": "string"})
        if df.empty:
            continue
        elig = align_and_filter_predictions(df, raw_df)
        for sid, grp in elig.groupby("sensor_id"):
            stats = compute_metrics(grp["y_true"], grp["y_pred"])
            rows.append(
                {
                    "run_id": pred_file.stem,
                    "model": str(grp["model"].iloc[0]),
                    "imputation": str(grp["imputation"].iloc[0]),
                    "availability": float(grp["availability"].iloc[0]),
                    "sensor_id": str(sid),
                    **stats,
                }
            )
    return pd.DataFrame(rows)


def compute_common_target_metrics(
    predictions_dir: Path,
    raw_df: pd.DataFrame,
    *,
    models: tuple[str, ...],
    imputations: tuple[str, ...],
    availability: float = 0.9,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-evaluate models on exact intersected (sensor_id, target_timestamp) targets."""
    loaded: dict[tuple[str, str], pd.DataFrame] = {}
    avail_pct = int(round(availability * 100))
    common_keys: pd.DataFrame | None = None

    for m in models:
        for imp in imputations:
            rid = f"{m}__{imp}__avail{avail_pct}__scale-original__seed{seed}"
            p_path = predictions_dir / f"{rid}.csv"
            if not p_path.exists():
                continue
            pdf = pd.read_csv(p_path, dtype={"sensor_id": "string"})
            if pdf.empty:
                continue
            elig = align_and_filter_predictions(pdf, raw_df)
            loaded[(m, imp)] = elig
            keys = elig[["sensor_id", "target_timestamp"]].drop_duplicates()
            common_keys = keys if common_keys is None else common_keys.merge(
                keys, on=["sensor_id", "target_timestamp"], how="inner"
            )

    if common_keys is None or common_keys.empty:
        return pd.DataFrame(), pd.DataFrame()

    overall_rows: list[dict[str, Any]] = []
    sensor_rows: list[dict[str, Any]] = []
    for (m, imp), elig in loaded.items():
        matched = elig.merge(common_keys, on=["sensor_id", "target_timestamp"], how="inner")
        stats = compute_metrics(matched["y_true"], matched["y_pred"])
        overall_rows.append(
            {
                "model": m,
                "imputation": imp,
                "availability": availability,
                **stats,
            }
        )
        for sid, grp in matched.groupby("sensor_id"):
            s_stats = compute_metrics(grp["y_true"], grp["y_pred"])
            sensor_rows.append(
                {
                    "model": m,
                    "imputation": imp,
                    "availability": availability,
                    "sensor_id": str(sid),
                    **s_stats,
                }
            )
    return pd.DataFrame(overall_rows), pd.DataFrame(sensor_rows)


def compute_qc_three_population_comparison(out_root: Path, raw_atm: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Decompose QC RMSE differences across raw, QC, and common target populations."""
    cfg_qc = dict(cfg)
    cfg_qc["protocol"] = {**cfg.get("protocol", {}), "ab_qc_max_diff": 50.0, "ab_qc_max_pm25": 500.0}
    raw_qc = load_canonical_research_dataset(cfg_qc)

    rows: list[dict[str, Any]] = []
    for m in ("rf", "xgboost", "cnn", "lstm", "lstm_am"):
        p_raw_path = out_root / "predictions" / f"{m}__mean__avail90__scale-original__seed42.csv"
        p_qc_path = out_root / "sensitivity" / "qc" / "predictions" / f"{m}__mean__avail90__scale-original__seed42.csv"
        if not (p_raw_path.exists() and p_qc_path.exists()):
            continue
        p_raw = pd.read_csv(p_raw_path, dtype={"sensor_id": "string"})
        p_qc = pd.read_csv(p_qc_path, dtype={"sensor_id": "string"})

        e_raw = align_and_filter_predictions(p_raw, raw_atm)
        e_qc = align_and_filter_predictions(p_qc, raw_qc)
        r_on_qc = align_and_filter_predictions(p_raw, raw_qc)

        common_keys = e_raw[["sensor_id", "target_timestamp"]].merge(
            e_qc[["sensor_id", "target_timestamp"]], on=["sensor_id", "target_timestamp"], how="inner"
        )
        c_raw = e_raw.merge(common_keys, on=["sensor_id", "target_timestamp"], how="inner")
        c_qc = e_qc.merge(common_keys, on=["sensor_id", "target_timestamp"], how="inner")

        m_raw = compute_metrics(e_raw["y_true"], e_raw["y_pred"])
        m_r_qc = compute_metrics(r_on_qc["y_true"], r_on_qc["y_pred"])
        m_qc = compute_metrics(e_qc["y_true"], e_qc["y_pred"])
        mc_raw = compute_metrics(c_raw["y_true"], c_raw["y_pred"])
        mc_qc = compute_metrics(c_qc["y_true"], c_qc["y_pred"])

        rows.append(
            {
                "model": m,
                "raw_pop_n": m_raw["n_samples"],
                "raw_pop_rmse": m_raw["RMSE"],
                "raw_model_on_qc_pop_n": m_r_qc["n_samples"],
                "raw_model_on_qc_pop_rmse": m_r_qc["RMSE"],
                "qc_pop_n": m_qc["n_samples"],
                "qc_pop_rmse": m_qc["RMSE"],
                "common_n": mc_raw["n_samples"],
                "common_raw_rmse": mc_raw["RMSE"],
                "common_qc_rmse": mc_qc["RMSE"],
            }
        )
    return pd.DataFrame(rows)


def run_evaluation(outputs_dir: str | Path | None = None) -> dict[str, Any]:
    """Generate original, common-target, sensor-wise, QC, and statistical outputs."""
    cfg = load_config()
    root = get_project_root()
    out_root = Path(outputs_dir) if outputs_dir is not None else root / cfg["paths"]["outputs_dir"]
    metrics_path = out_root / "metrics" / "experiment_metrics.csv"
    figures_dir = out_root / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_canonical_research_dataset(cfg)
    df = pd.read_csv(metrics_path)
    primary = df[df["scale"] == "original"].copy()
    valid = primary[primary["n_samples"] > 0].copy()

    # Coverage-aware table (26,258 total genuine test observations in atm_mean)
    cov_df = primary.copy()
    cov_df["target_coverage_pct"] = (cov_df["n_samples"] / 26258.0 * 100.0).round(2)
    cov_df["condition_status"] = np.where(
        cov_df["n_samples"] > 0, "completed_valid", "completed_zero_targets"
    )
    cov_df.to_csv(out_root / "metrics" / "coverage_aware_metrics.csv", index=False)

    # Original condition-specific plots
    _save_bar_metric(valid, "RMSE", figures_dir / "rmse_comparison.png", "Mean RMSE by Model and Imputation (Condition-Specific n)")
    _save_bar_metric(valid, "MAE", figures_dir / "mae_comparison.png", "Mean MAE by Model and Imputation (Condition-Specific n)")
    _save_bar_metric(valid, "R2", figures_dir / "r2_comparison.png", "Mean R² by Model and Imputation (Condition-Specific n)")
    _save_availability_curve(valid, figures_dir / "performance_vs_availability.png")
    _save_imputation_curve(valid, figures_dir / "performance_vs_imputation.png")
    _save_model_boxplot(valid, figures_dir / "model_comparison.png")

    # Sensor-wise metrics
    sensor_df = compute_sensor_wise_metrics(out_root / "predictions", raw_df)
    sensor_df.to_csv(out_root / "metrics" / "sensor_wise_metrics.csv", index=False)

    # Fair common-target comparisons at 90% availability
    models_5 = ("rf", "xgboost", "cnn", "lstm", "lstm_am")
    common_all4, common_all4_sensor = compute_common_target_metrics(
        out_root / "predictions", raw_df, models=models_5, imputations=("none", "mean", "knn", "kriging"), availability=0.9
    )
    common_imp3, common_imp3_sensor = compute_common_target_metrics(
        out_root / "predictions", raw_df, models=models_5, imputations=("mean", "knn", "kriging"), availability=0.9
    )
    if not common_all4.empty:
        common_all4.to_csv(out_root / "metrics" / "common_target_metrics_avail90_all4.csv", index=False)
        n_c4 = int(common_all4["n_samples"].iloc[0])
        _save_bar_metric(
            common_all4, "RMSE", figures_dir / "common_target_rmse_all4.png",
            f"Common-Target RMSE at 90% Availability (All 4 Conditions, n={n_c4})"
        )
    if not common_imp3.empty:
        common_imp3.to_csv(out_root / "metrics" / "common_target_metrics_avail90_imputed3.csv", index=False)
        n_c3 = int(common_imp3["n_samples"].iloc[0])
        _save_bar_metric(
            common_imp3, "RMSE", figures_dir / "common_target_rmse_imputed3.png",
            f"Common-Target RMSE at 90% Availability (Imputed Conditions, n={n_c3})"
        )

    # Statistical analysis: preserve original cross-model + add sensor-blocked common-target tests
    stat_summary: dict[str, Any] = {}
    avail90 = valid[valid["availability"] == 0.9]
    pivot_rmse = avail90.pivot_table(index="model", columns="imputation", values="RMSE", aggfunc="mean")
    if pivot_rmse.shape[0] >= 2 and pivot_rmse.shape[1] >= 3 and not pivot_rmse.isna().any().any():
        fried = friedman_test_with_effect_size(pivot_rmse)
        wilcoxon_posthoc(pivot_rmse, baseline_col="none").to_csv(out_root / "metrics" / "wilcoxon_posthoc.csv", index=False)
        nemenyi_posthoc(pivot_rmse, baseline_col="none").to_csv(out_root / "metrics" / "nemenyi_posthoc.csv", index=False)
        stat_summary["original_avail90_cross_model_friedman"] = fried

    # Sensor-blocked (N=8 sensors) statistical tests on common targets for LSTM & RF & all models
    if not common_imp3_sensor.empty:
        sb_piv = common_imp3_sensor[common_imp3_sensor["model"] == "lstm"].pivot_table(
            index="sensor_id", columns="imputation", values="RMSE", aggfunc="mean"
        )
        if sb_piv.shape[0] >= 3 and sb_piv.shape[1] >= 3:
            sb_fried = friedman_test_with_effect_size(sb_piv)
            sb_wilc = wilcoxon_posthoc(sb_piv, baseline_col="kriging")
            sb_nem = nemenyi_posthoc(sb_piv, baseline_col="kriging")
            sb_wilc.to_csv(out_root / "metrics" / "sensor_blocked_wilcoxon_lstm_imputed3.csv", index=False)
            sb_nem.to_csv(out_root / "metrics" / "sensor_blocked_nemenyi_lstm_imputed3.csv", index=False)
            cd = float(sb_nem["critical_difference"].iloc[0]) if not sb_nem.empty else 0.0
            _save_stat_rank_plot(
                sb_fried["average_ranks"], cd, figures_dir / "statistical_significance.png",
                f"Sensor-Blocked Ranks (LSTM @ 90%, Common Targets n={int(common_imp3['n_samples'].iloc[0])}, N=8 sensors)"
            )
            stat_summary["sensor_blocked_lstm_imputed3_friedman"] = sb_fried

    # QC 3-population comparison
    qc_comp = compute_qc_three_population_comparison(out_root, raw_df, cfg)
    if not qc_comp.empty:
        qc_comp.to_csv(out_root / "metrics" / "qc_three_population_comparison.csv", index=False)
        _save_qc_plot(qc_comp, figures_dir / "qc_sensitivity.png")

    best_row = valid.loc[valid["RMSE"].idxmin()].to_dict() if not valid.empty else {}
    summary = {
        "total_matrix_rows": int(len(primary)),
        "non_empty_rows": int(len(valid)),
        "empty_window_rows": int(len(primary) - len(valid)),
        "best_condition": best_row,
        "mean_rmse_ci_95": bootstrap_mean_ci(valid["RMSE"]),
        "statistics": stat_summary,
    }
    (out_root / "metrics" / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate completed experiment matrix and generate figures.")
    parser.add_argument("--outputs-dir", default=None)
    args = parser.parse_args()
    summary = run_evaluation(args.outputs_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
