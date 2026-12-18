# Stage 4 Critical Audit Report

**Project:** Reproduction of *"PM₂.₅ Performance Analysis Under Varying Imputation Strategies for Incomplete Sensor Data"* — Chowdhury, Ejaz, & Choudhury (*Scientific Reports* 16, Article 29970, 2026)  
**Branch:** `krishna` (uncommitted Stage 4 audit)

---

## 1. Findings & Methodological Defects Identified

1. **Experiment Integrity Audit (`60/60` primary runs):**
   - `40` conditions completed with valid predictions (`n_samples > 0`); `20` conditions at `60%` and `30%` availability completed with `n_samples = 0` (`RMSE = NaN`, zero 25-hour contiguous windows).
   - `0` duplicate `(sensor_id, target_timestamp)` prediction records; `37,165` imputed rows properly excluded from evaluation; `0.0` maximum RMSE discrepancy upon independent recomputation from saved CSVs.
2. **Population-Selection Bias in Stage 3 Comparison (`n=2,103` vs `n=25,276–26,090`):**
   - In Stage 3, `none @ 90%` was evaluated on only `2,103` spike-free contiguous windows (`8.0%` of test observations), while `mean`/`knn`/`kriging` were evaluated on `25,276–26,090` (`96.3%–99.4%`), including `24491` Channel B spikes.
   - Re-evaluating all conditions on the **exact same `2,103` targets** (`common_target_metrics_avail90_all4.csv`) collapses `rf + kriging` RMSE from `43.196` to **`9.002`** and `lstm + kriging` from `44.008` to **`8.178`**, proving that >80% of `none`'s apparent RMSE advantage was selection bias.
3. **PM₂.₅ QC 3-Population Decomposition (`90%` `mean`):**
   - `raw_pop` (`n=25,276`): `RMSE = 43.336–49.966`.
   - `raw_model_on_qc_pop` (`n=25,193`): `RMSE = 19.186–41.700` (raw-trained models still suffer from corrupted `24491` spikes in training & 24h input windows).
   - `common_targets` (`n=24,134`): `raw_model = 39.229–48.513` vs **`qc_model = 4.220–5.623`**, proving the improvement comes from removing corrupted spikes from both training/input windows and target readings.
4. **CNN `log_duan` Failure (`RMSE = 453,631.4`):**
   - `forward_log_transform`, `fit_duan_smearing_factor` (`2.0142`), and `inverse_log_duan` are mathematically sound.
   - Early stopping halted CNN at `4` epochs (`lr=1e-4`, `patience=3`, `best_val_mse=1.053`); 99% of test predictions were normal (`<= 73.05 µg/m³`), while **one extreme outlier window** extrapolated linearly in log-space to `z_hat ≈ 16.08`, yielding `exp(16.08) * 2.014 - 1 = 19,503,553 µg/m³`. Documented honestly as an optimization/extrapolation instability.
5. **Statistical Design Defect:**
   - Stage 3 treated `5` models as independent blocks (`N=5`) on mismatched `n`.
   - Corrected **sensor-blocked** Friedman (`N=8` sensors) on common imputed targets (`n=25,276`, `lstm @ 90%`) ranks `kriging` **`#1` (`1.625`)**, `mean` `#2` (`1.750`), `knn` `#3` (`2.625`) ($\chi^2_F = 4.75, p = 0.0930$, Kendall's $W = 0.297$).
6. **Empty Conditions (`20/60` at `60%`/`30%`):**
   - Caused by the mathematical impossibility of `25` consecutive non-missing hours under `60%`/`30%` uniform random masking ($0.6^{25} = 2.8 \times 10^{-6}$) for `none`, `mean` (<50% sensors), and `kriging` (<3 sensors). Preserved honestly as `n_samples=0` rather than weakening the 24h sequence contract.

---

## 2. Corrections Implemented
- [`scripts/evaluate.py`](../scripts/evaluate.py): Added `compute_common_target_metrics`, `compute_qc_three_population_comparison`, `coverage_aware_metrics.csv`, sensor-blocked Friedman/Wilcoxon/Nemenyi tests (`N=8` sensors), and common-target plots (`common_target_rmse_all4.png`, `common_target_rmse_imputed3.png`).
- Completed Strategy A (`meteo=none`) sensitivity for `lstm` (`RMSE=55.4590`, `n=18,296`) and `lstm_am` (`RMSE=55.1165`, `n=18,296`) so all 5 models are covered.
- [`tests/test_stage3_protocol.py`](../tests/test_stage3_protocol.py): Added `test_log_duan_numerical_stability_and_non_positive_rejection`.

---

## 3. Exact Reproduction Completion Status
- **Complete:** Stage 0–2 pipeline, 60-cell `staged_exploratory` matrix, `atm_qc` sensitivity (`5/5`), `table8_log` (`5/5`), Strategy A `meteo_none` (`5/5`), common-target & sensor-blocked evaluation, 10 figures, and 84 unit tests.
- **Outstanding for exhaustive paper reproduction:** Full `960`-combo RF grid, full `61,440`-combo XGBoost grid, `200`-epoch DL runs, and 5-seed Table 12 repeated LSTM runs.
