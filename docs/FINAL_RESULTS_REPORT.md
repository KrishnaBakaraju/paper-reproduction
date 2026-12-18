# Final Research Reproduction Report — DWDM PM₂.₅ Analysis

**Paper:** *PM₂.₅ Performance Analysis Under Varying Imputation Strategies for Incomplete Sensor Data* — Chowdhury, Ejaz, & Choudhury (*Scientific Reports* 16, Article 29970, 2026)  
**Branch:** `krishna` (Stage 5 Academic Validation)  
**Execution Mode:** `staged_exploratory` (workstation-constrained; exhaustive grids & 200-epoch budgets preserved in config)

---

## 1. Abstract
This report documents an end-to-end, leakage-controlled reproduction of Chowdhury et al. (2026) comparing four missing-data strategies (`none`, `mean`, `knn`, `kriging`) across three data availability levels (`90%`, `60%`, `30%`) and five forecasting models (`rf`, `xgboost`, `cnn`, `lstm` stacked BiLSTM, `lstm_am`) on 2023–2024 hourly Edmonton PurpleAir and Alberta AQMS observations (`140,352` sensor-hour rows). All `60` primary conditions were executed in `staged_exploratory` mode (`40` non-empty, `20` zero-target conditions at `60%`/`30%` availability), alongside `table8_log`, `atm_qc`, and `meteo_none` sensitivity arms and `84/84` passing unit/integration tests. Critical Stage 4–5 auditing revealed that apparent superiority of `none` in raw condition-specific comparisons (`RMSE = 7.7353`, `n = 2,103`) was largely an artifact of target-population selection bias (`8.0%` spike-free contiguous windows vs. `96.3%–99.4%` full windows containing sensor `24491` Channel B saturation faults). Under fair common-target evaluation (`n = 2,103`), `lstm + knn` (`7.9447`), `lstm + kriging` (`8.1776`), and `rf + kriging` (`9.0022`) perform comparably to `lstm + none` (`7.7353`). Under `atm_qc` filtering (`|A-B| <= 50 µg/m³`, `<= 500 µg/m³`, `n = 24,847`), RMSE drops from `43.3–50.0` to `4.25–5.64 µg/m³` (`R² = 0.847–0.913`, `MAE = 2.17–3.27 µg/m³`).

---

## 2. Introduction and Research Objective
Low-cost PurpleAir PA-II PM₂.₅ sensors frequently experience intermittent outages and sensor faults. Chowdhury et al. (2026) evaluate how spatial imputation (`mean`, geographic `knn`, `kriging`) versus complete-case deletion (`none`) affects short-term (`24h -> 1h`) PM₂.₅ forecasting across classical ML (`rf`, `xgboost`) and deep learning (`cnn`, stacked `bilstm`, `lstm_am`). Our objective is a **faithful, transparent reproduction** that separates paper-confirmed specifications from documented engineering assumptions.

---

## 3. Dataset and Data Warehousing Pipeline
- **Study Scope:** `8` Edmonton PurpleAir sensors (`24481`, `24491`, `24513`, `27709`, `52583`, `53143`, `53221`, `53321`) paired with `4` Alberta AQMS stations (`1726`, `1724`, `1722`, `1224`), `2023-01-01T00:00:00Z` to `2024-12-31T23:00:00Z` (`17,544` hours/sensor = `140,352` rows).
- **Provenance & Handoffs:** Raw PurpleAir (`40` chunks, `135,619` returned hours, `96.63%` coverage) and Alberta DMP AQMS exports (`7` segments, handling the `2024-03-01` MST operator handoffs `1530→1722`, `1029→1726`, `1671→1724` with `0` gaps/overlaps) are stored in `data/raw/` (gitignored) and aligned into [`data/processed/edmonton_pm25_aqms_2023_2024_wide.csv`](../data/processed/edmonton_pm25_aqms_2023_2024_wide.csv) (`26` columns, `25.08 MB`).
- **Integration Dataset:** [`data/synthetic/synthetic_pm25_90d.csv`](../data/synthetic/synthetic_pm25_90d.csv) (`17,280` rows) is used strictly for software testing.

---

## 4. Preprocessing and Quality Control
- **Wide-to-Canonical Projection ([`src/data/canonicalize.py`](../src/data/canonicalize.py)):** Provisional primary target `atm_mean` (`(pm25_atm_a + pm25_atm_b) / 2`), preserving immutable `pm25_observed`.
- **Meteorological Missingness (Strategy C):** AQMS `1224` lacks wind speed/direction across `37.813%` of hours (including the final `20%` test split), which would drop `52583` and `53221` completely under Strategy A (`drop_incomplete_windows`: `70.93%` test targets retained). Strategy C (`spatial_train_median` in [`src/experiments/protocol.py`](../src/experiments/protocol.py)) imputes missing scalar meteorology via contemporaneous per-timestamp spatial mean across available AQMS stations (fallback: train-only median) and missing `wind_direction_deg` via **circular mean** (`atan2(mean(sin θ), mean(cos θ)) mod 360`), retaining `97.98%` (`25,728 / 26,258`) of genuine test targets across all `8` sensors.
- **Channel Anomaly:** Sensor `24491` exhibits `275` hours `> 500 µg/m³` on Channel B (`max = 1,724.7 µg/m³` in `atm_mean`), pulling raw `24491` mean to `45.425 µg/m³` vs. `16.668 µg/m³` under `atm_qc`.

---

## 5. Missingness Simulation
Reproducible stratified random masks (`seed=42`, [`src/missingness/masks.py`](../src/missingness/masks.py)) retain `90%`, `60%`, and `30%` of originally observed PM₂.₅ values (`observed_subset` mode) without modifying `pm25_observed`. Identical masks are shared across all five models.

---

## 6. Imputation Methods
- **`none`:** `drop_missing_pm25_rows` baseline.
- **`mean`:** Cross-sensor mean at matching `timestamp` when `>= 50%` of sensors are available.
- **`knn`:** `k = 3` nearest available sensors by Haversine distance (`inverse_distance` weighting, deterministic tie-breaking).
- **`kriging`:** Ordinary Kriging (`spherical` variogram, `local_tangent_km` projection, `pooled_empirical_ols` isolated strictly within `train`, `validation`, and `test` splits to prevent variogram leakage).

---

## 7. Model Architectures
- **Member 3 ([`src/models/classical.py`](../src/models/classical.py)):** `RandomForestRegressor` and `XGBRegressor` on `24`-hour lagged PM₂.₅ + origin meteorology + static coordinates (`31` features).
- **Member 4 (`PyTorch 2.11.0+cu128`, RTX 3050 6 GB):**
  - `cnn` ([`src/models/cnn.py`](../src/models/cnn.py)): `Conv1D(64, k=5, ReLU) -> MaxPool1D(2) -> Dropout(0.3) -> Flatten -> Dense(32, ReLU) -> Dense(1)`, `Adam(1e-4)`, `bs=64`.
  - `lstm` ([`src/models/lstm.py`](../src/models/lstm.py)): Stacked `BiLSTM(64) -> Dropout(0.3) -> BiLSTM(32) -> Dropout(0.3) -> Dense(1, L2=0.01)`, `Adam(1e-3)`, `bs=16`.
  - `lstm_am` ([`src/models/lstm_attention.py`](../src/models/lstm_attention.py)): `variant="table7"` (`BiLSTM(64) -> TemporalAttention -> Linear(128->64) -> BiLSTM(32) -> Dropout(0.3) -> Dense(1)`), `Adam(1e-3)`, `bs=16`.

---

## 8. Hyperparameter Optimization & Exact Reproduction Gaps

| Component | Paper Specification | Executed (`staged_exploratory`) | Outstanding for Exact Reproduction |
|---|---|---|---|
| **RF Grid** | `960` combos × 5-fold CV | `3` staged candidates × 2-fold CV (`n_estimators <= 200`) | Full `960` combos × 5-fold CV (~`25+ days`/cond on 1 workstation) |
| **XGBoost Grid** | `61,440` combos × 5-fold CV + ES | `6` staged candidates × 3-fold CV + ES (`20`) | Full `61,440` combos × 5-fold CV (~`14 days`/cond) |
| **DL Epochs** | `max_epochs=200`, `patience=10` | `cnn`: `20`/`5`; `lstm`: `12`/`4`; `lstm_am`: `8`/`3` | Full `200`-epoch budget in TF `2.14` / Keras |
| **Table 12 Runs** | `5` repeated `lstm @ 90%` seeds | `1` seed (`42`) across all `5` models at `90%` | `4` additional seeds (`43–46`) × `4` imputations |
| **60% / 30% Cells** | `60` matrix cells | `40` non-empty, `20` `n=0` (no 25h contiguous runs) | Alternative non-contiguous/shorter-lag handling if desired |

---

## 9. Experimental Design & Requirement Compliance Matrix

| Paper Requirement | Classification | Evidence / Module |
|---|---|---|
| 8 Edmonton PurpleAir + 4 AQMS stations (2023–2024) | **Exact reproduction** | `edmonton_pm25_aqms_2023_2024_wide.csv` (`140,352 × 26`) |
| 90% / 60% / 30% availability masks | **Reproduced with documented assumption** | `configs/missingness.yaml` (`observed_subset`, `random`, `seed=42`) |
| `none`, `mean` (`>=50%`), `knn`, `kriging` | **Reproduced with documented assumption** | `src/missingness/*` (configurable `k=3`, spherical OK) |
| 24h input -> 1h forecast, 8 features, 80/20 split | **Reproduced with documented assumption** | `src/experiments/protocol.py` (per-sensor `(24, 8)`, chronological, Strategy C) |
| RF, XGBoost, CNN, BiLSTM, LSTM-AM training | **Workstation-constrained approximation** | `staged_exploratory` runs in `outputs/metrics/experiment_metrics.csv` |
| Log + Duan smearing & QC comparison | **Sensitivity analysis** | `outputs/sensitivity/table8_log/`, `outputs/sensitivity/qc/` |
| Exhaustive 61,440 XGB / 960 RF / 5-seed Table 12 | **Not reproduced** | Preserved in `configs/models.yaml` & `configs/experiments.yaml` |

---

## 10. Evaluation Methodology
[`src/evaluation/metrics.py`](../src/evaluation/metrics.py) aligns predictions on `(sensor_id, target_timestamp)` against unmasked raw data and evaluates strictly on `pm25_observed == True` in original µg/m³ units (`MAE`, `RMSE`, `R²`, `n_samples`). [`scripts/evaluate.py`](../scripts/evaluate.py) computes both condition-specific metrics and fair common-target intersections.

---

## 11. Primary Results (Condition-Specific Populations)
Out of `60` primary cells (`9,004.4s` total runtime): `40` completed with `n > 0` and `20` completed with `n = 0` (`none` at `60%`/`30%`, `mean` and `kriging` at `30%`).
- **Condition-specific lowest RMSE:** `lstm + none @ 90%` (`RMSE = 7.7353`, `MAE = 2.8792`, `R² = 0.8157`, `n = 2,103`), evaluated only on `8.0%` of test observations (spike-free contiguous windows).
- **Full-coverage (`n = 26,090`) @ `90%`:** `rf + kriging` (`RMSE = 43.1956`, `MAE = 6.1811`, `R² = 0.4148`), `lstm + kriging` (`RMSE = 44.0077`, `MAE = 5.5204`, `R² = 0.3926`).
- **Figures:** [`rmse_comparison.png`](../outputs/figures/rmse_comparison.png), [`mae_comparison.png`](../outputs/figures/mae_comparison.png), [`r2_comparison.png`](../outputs/figures/r2_comparison.png), [`performance_vs_availability.png`](../outputs/figures/performance_vs_availability.png), [`performance_vs_imputation.png`](../outputs/figures/performance_vs_imputation.png), [`model_comparison.png`](../outputs/figures/model_comparison.png).

---

## 12. Common-Target Results (`90%` Availability)
- **All 4 conditions intersected (`n = 2,103`, [`common_target_rmse_all4.png`](../outputs/figures/common_target_rmse_all4.png)):** `lstm + none` (`7.7353`), `lstm + knn` (`7.9447`), `lstm + kriging` (`8.1776`), `rf + kriging` (`9.0022`). Over `80%` of `none`'s apparent advantage in Section 11 disappears once evaluated on matched targets.
- **Imputed 3 conditions intersected (`n = 25,276`, [`common_target_rmse_imputed3.png`](../outputs/figures/common_target_rmse_imputed3.png)):** `rf + mean` (`RMSE = 43.3363`, `R² = 0.4286`), `rf + kriging` (`RMSE = 43.8545`, `R² = 0.4149`), `lstm + kriging` (`RMSE = 44.6910`, lowest `MAE = 5.5858`, `R² = 0.3923`). *(Restriction caveat: `all4` excludes spike-heavy windows around outages; `imputed3` retains `96.3%` of test targets.)*

---

## 13. QC Sensitivity Analysis (`90%` `mean`, [`qc_sensitivity.png`](../outputs/figures/qc_sensitivity.png))

| Model | Raw Pop (`n=25,276`) RMSE | Raw Model on QC Pop (`n=25,193`) RMSE | QC Model on QC Pop (`n=24,847`) MAE / RMSE / R² | Common (`n=24,134`) Raw vs. QC RMSE |
|---|---:|---:|---|---:|
| `rf` | `43.336` | `41.700` | `2.218` / `4.251` / `0.913` | `39.229` vs. **`4.220`** |
| `xgboost` | `45.326` | `28.538` | `2.165` / `4.249` / `0.913` | `43.774` vs. **`4.220`** |
| `cnn` | `49.966` | `33.723` | `3.269` / `5.640` / `0.847` | `48.513` vs. **`5.623`** |
| `lstm` | `45.244` | `29.191` | `2.355` / `4.301` / `0.911` | `43.683` vs. **`4.278`** |
| `lstm_am` | `46.781` | `19.186` | `2.526` / `4.351` / `0.909` | `45.536` vs. **`4.329`** |

Removing `24491` Channel B saturation spikes from **both** training/input windows and targets reduces common-target RMSE by ~`90%` (`39.2–48.5` → `4.22–5.62 µg/m³`).

---

## 14. Statistical Findings ([`statistical_significance.png`](../outputs/figures/statistical_significance.png))
- **Sensor-blocked Friedman (`N = 8` sensors, `lstm @ 90%`, `n = 25,276` common targets across `mean`, `knn`, `kriging`):** `kriging` ranks `#1` (`1.625`), `mean` `#2` (`1.750`), `knn` `#3` (`2.625`); $\chi^2_F = 4.75$, $p = 0.0930$, Kendall's $W = 0.297$ (sensor-blocked Wilcoxon `p >= 0.148`, Nemenyi `CD = 1.172`, `p >= 0.112`).
- **Limitations:** With `N = 8` spatial stations (which are also spatially correlated within Edmonton) and `1` seed (`42`), post-hoc power is limited; Table 12's 5-seed LSTM test (`Wilcoxon` vs. `Nemenyi` discrepancy) remains unexecuted.

---

## 15. Comparison with the Original Paper
Paper's best cell (`LSTM-AM + Kriging @ 90%`): `R² = 0.9602`, `MAE = 1.7815`, `RMSE = 4.5208`. Our `atm_qc` models achieve similar `RMSE` (`4.25–4.35`), but `MAE` (`2.17–2.53`) and `R²` (`0.909–0.913`) remain worse than the paper's `1.7815` / `0.9602`—reflecting `staged_exploratory` budgets, `1224` wind missingness, and unresolved paper details (e.g., split mode, exact QC/log/LSTM-AM ordering).

---

## 16. Limitations
1. `staged_exploratory` search/epoch budgets rather than exhaustive paper grids.
2. `20/60` empty-window conditions at `60%`/`30%` availability under `24h` contiguous windowing.
3. Un-QC'd `24491` Channel B saturation faults dominate raw RMSE; `cnn` `log_duan` extrapolated on one outlier (`453,631.4`) at 4 epochs.
4. `UTC` timezone and `observed_subset` availability remain documented provisional conventions.

---

## 17. Conclusion and Future Work
The pipeline, tests (`84/84` passing), and fair common-target/QC diagnostics establish a rigorous, reproducible foundation. Future cluster runs should execute the preserved exhaustive RF/XGBoost grids, 200-epoch DL runs, and 5-seed Table 12 LSTM tests.
