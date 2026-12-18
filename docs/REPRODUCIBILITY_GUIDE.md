# Reproducibility Guide

## 1. Environment Setup
```bash
git checkout krishna
pip install -r requirements.txt
```
Verified environment: Python `3.10.11`, `numpy 2.2.6`, `pandas 2.3.3`, `scipy 1.15.3`, `scikit-learn 1.7.2`, `xgboost 3.2.0`, `torch 2.11.0+cu128` (`NVIDIA GeForce RTX 3050 6GB Laptop GPU`).

## 2. Verification & Unit Tests
```bash
python -m unittest discover -s tests -v
```

## 3. Reproducing Staged Exploratory Experiments
```bash
# Primary 60-cell matrix (resumable; skips completed run_ids)
python -m scripts.run_experiments --models xgboost cnn --imputations none mean knn kriging --availabilities 0.9 0.6 0.3 --search-mode staged --cv-folds 3 --max-xgb-candidates 6 --dl-max-epochs 20 --dl-patience 5
python -m scripts.run_experiments --models rf --imputations none mean knn kriging --availabilities 0.9 0.6 0.3 --search-mode staged --cv-folds 2 --max-rf-candidates 3
python -m scripts.run_experiments --models lstm --imputations none mean knn kriging --availabilities 0.9 0.6 0.3 --search-mode staged --dl-max-epochs 12 --dl-patience 4
python -m scripts.run_experiments --models lstm_am --imputations none mean knn kriging --availabilities 0.9 0.6 0.3 --search-mode staged --dl-max-epochs 8 --dl-patience 3

# Sensitivity arms
python -m scripts.run_experiments --models all --imputations none --availabilities 0.9 --scale log_duan --search-mode staged --cv-folds 2 --max-rf-candidates 3 --max-xgb-candidates 6 --dl-max-epochs 8 --dl-patience 3 --outputs-dir outputs/sensitivity/table8_log
python -m scripts.run_experiments --models all --imputations mean --availabilities 0.9 --ab-qc --search-mode staged --cv-folds 2 --max-rf-candidates 3 --max-xgb-candidates 6 --dl-max-epochs 6 --dl-patience 3 --outputs-dir outputs/sensitivity/qc
python -m scripts.run_experiments --models all --imputations mean --availabilities 0.9 --meteo-imputation none --search-mode staged --cv-folds 2 --max-rf-candidates 3 --max-xgb-candidates 6 --dl-max-epochs 6 --dl-patience 3 --outputs-dir outputs/sensitivity/meteo_none
```

## 4. Reproducing Exhaustive Paper Mode (Cluster Recommended)
```bash
python -m scripts.run_experiments --models all --imputations none mean knn kriging --availabilities 0.9 0.6 0.3 --search-mode exhaustive
```

## 5. Evaluation & Plot Regeneration
```bash
python -m scripts.evaluate
```
Expected outputs:
- Metrics: `outputs/metrics/{experiment_metrics, coverage_aware_metrics, common_target_metrics_avail90_all4, common_target_metrics_avail90_imputed3, sensor_wise_metrics, qc_three_population_comparison, wilcoxon_posthoc, nemenyi_posthoc, sensor_blocked_wilcoxon_lstm_imputed3, sensor_blocked_nemenyi_lstm_imputed3}.csv` and `evaluation_summary.json`
- Figures (`outputs/figures/`): `rmse_comparison.png`, `mae_comparison.png`, `r2_comparison.png`, `common_target_rmse_all4.png`, `common_target_rmse_imputed3.png`, `performance_vs_availability.png`, `performance_vs_imputation.png`, `model_comparison.png`, `statistical_significance.png`, `qc_sensitivity.png`
