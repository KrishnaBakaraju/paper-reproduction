# Member 3 & Member 4 Implementation Plan and Contract Audit

**Project:** Reproduction of *"PM₂.₅ Performance Analysis Under Varying Imputation Strategies for Incomplete Sensor Data"* — Chowdhury, Ejaz, & Choudhury (*Scientific Reports* 16, Article 29970, 2026)  
**Branch:** `krishna` (`391d919`)  
**Authoritative Contract:** [`docs/DWDM_PM25_Four_Member_Implementation_Contract.md`](DWDM_PM25_Four_Member_Implementation_Contract.md)  
**Status:** Stage 2 Integrated on `krishna` (Members 3 & 4 merged, `80/80` tests passing, `scripts/run_experiments.py` ready; see [`docs/STAGE_2_INTEGRATION_REPORT.md`](STAGE_2_INTEGRATION_REPORT.md))

---

## 1. Executive Summary

Members 1 and 2 have completed data acquisition, preprocessing, missingness simulation, and spatial imputation on branch `krishna`. Stage 0 shared infrastructure (`configs/models.yaml`, `configs/experiments.yaml`, `src/data/canonicalize.py`, `src/experiments/protocol.py`, `src/evaluation/metrics.py`, `src/common/seeds.py`, `src/common/logging.py`, and [`docs/SHARED_EXPERIMENTAL_PROTOCOL.md`](SHARED_EXPERIMENTAL_PROTOCOL.md)) is now implemented and tested.

Remaining model-specific dependencies (`xgboost` for Member 3) and optional DL framework choices (`torch 2.11.0+cu128` installed vs. `tensorflow`/`keras`) are documented for Members 3 and 4.

---

## 2. Repository and Contract Audit

### 2.1 Verified Repository Inventory

| Component | Verified State | Notes |
|---|---|---|
| Research dataset | `data/processed/edmonton_pm25_aqms_2023_2024_wide.csv` | `140,352` rows × `26` cols (`26.29 MB`), genuine 2023–2024 Edmonton data |
| Supporting metadata | `data/interim/sensor_metadata_table.csv`, `aqms_handoff_mapping.csv`, `data/processed/preprocessing_manifest.json`, `data_quality_report.json` | All readable; `0` failed/ambiguous joins |
| Synthetic dataset | `data/synthetic/synthetic_pm25_90d.csv` | `17,280` rows × `12` cols (`1.66 MB`), integration testing only |
| Member 1 & 2 code | `src/common/config.py`, `src/common/schema.py`, `src/data/*`, `src/missingness/*` | Stage-aware validation (`raw`, `masked`, `imputed`); `65/65` tests pass |
| Configs | `configs/base.yaml`, `configs/data.yaml`, `configs/missingness.yaml` | `load_config()` merges these 3; `models.yaml` & `experiments.yaml` absent |
| Member 3 & 4 code | `src/models/*`, `src/evaluation/*`, `src/common/seeds.py`, `src/common/logging.py` | **Not yet created** |
| Environment | Python `3.10.11`, `numpy 2.2.6`, `pandas 2.3.3`, `scipy 1.15.3`, `sklearn 1.7.2`, `torch 2.11.0+cu128` | `xgboost=None`, `tensorflow=None`, `keras=None`, CUDA `True` (RTX 3050 6GB) |

### 2.2 Contract Compliance Matrix

| Area | Status | Severity | Verified Finding |
|---|---|---|---|
| Data loading & 12-col schema | Ready for synthetic; gap for wide CSV | **BLOCKER** | `load_processed_data` / `validate_processed_data` expect 12 columns (`pm25`, `pm25_observed`), whereas the real CSV has 26 columns with 4 raw PM₂.₅ channels |
| Shared model/eval scaffolding | Missing | **BLOCKER** | `src/models/`, `src/evaluation/`, `configs/models.yaml`, `configs/experiments.yaml` do not exist |
| ML/DL dependencies | Incomplete | **BLOCKER** | `xgboost` missing; `tensorflow`/`keras` missing (`torch+cu128` present) |
| Feature & tensor layout | Ambiguous in paper | **HIGH** | Per-sensor `(N, 24, 8)` vs. multi-sensor `(N, 24, 64)` and tabular lag representation (`build_ml_features`) unresolved |
| Split & Kriging leakage | Risk present | **HIGH** | 80/20 chronological vs. random split unresolved; `pooled_empirical_ols` Kriging leaks if run on combined train+test |
| XGBoost exhaustive grid | Compute bottleneck | **HIGH** | Paper grid has `61,440` combos × 5 folds = `307,200` fits per condition (`3.68M` fits across 12 conditions) |
| AQMS `1224` wind missingness | Data limitation | **HIGH** | Sensors `52583` & `53221` have `37.813%` missing `wind_speed_mps` and `wind_direction_deg`; RF/DL cannot consume raw `NaN` features without policy |
| Log transform & LSTM-AM order | Ambiguous in paper | **MEDIUM** | Exact log offset, Duan smearing scope, and LSTM-AM attention/reshape placement unspecified |
| Timezone & stat post-hoc | Unresolved in paper | **MEDIUM** | `UTC` provisional; Table 12 says Nemenyi vs. prose Wilcoxon; "additional five runs" ambiguous |
| Output serialization | Minor constraint | **LOW** | `pyarrow`/`fastparquet` not installed; use CSV/JSON/NPZ or add `pyarrow` if needed |

---

## 3. Blockers and Unresolved Decisions (Team Sign-Off Required)

Before Member 3 or Member 4 writes training code, the team must freeze these decisions in `configs/models.yaml` and `configs/experiments.yaml`:

1. **Wide-to-Canonical PM₂.₅ Projection (`BLOCKER`):**
   - *Option A (Recommended default):* `pm25 = (pm25_atm_a + pm25_atm_b) / 2` with `pm25_observed = pm25_atm_a_observed & pm25_atm_b_observed` (or single-channel fallback if one channel is `NaN`), plus sensitivity run with A/B spike QC (`|A - B| > threshold` or `> 500 µg/m³` masked to `NaN` on `24491`, `53143`, `53221`, `24513`).
   - *Option B:* `pm25_cf_1` average.
2. **Deep Learning Framework (`BLOCKER`):**
   - *Option A (Recommended for local hardware):* **PyTorch 2.11.0+cu128** (already installed, GPU-accelerated on RTX 3050 6 GB), replicating exact Keras layer math/hyperparameters.
   - *Option B:* Install TensorFlow 2.14 / Keras (note: native Windows TensorFlow >2.10 is CPU-only unless run in WSL2).
3. **Train / Validation / Test Split (`HIGH`):**
   - *Chronological 80/20* per sensor (e.g., first ~19.2 months train, last ~4.8 months test, with last 10–15% of train as DL validation) — prevents temporal leakage and matches real forecasting — vs. *random 80/20* window split.
4. **Input Tensor & Feature Alignment (`HIGH`):**
   - Confirm **per-sensor** sliding window `(24, 8)` predicting `pm25(sensor_i, t + 1)` vs. multi-sensor `(24, 64)`. Per-sensor `(24, 8)` scales cleanly across `none` (row deletion) and imputation conditions.
5. **Covariate `NaN` Policy (`HIGH`):**
   - How to handle `1224`'s `37.813%` missing wind speed/direction in `mean`/`knn`/`kriging` conditions (XGBoost handles `NaN` natively; RF and DL require either dropping incomplete covariate windows, imputing meteorology separately, or omitting wind in a documented sensitivity check).

---

## 4. Member 3 Implementation Plan (Random Forest & XGBoost)

### 4.1 Input Data, Feature Engineering & Target Construction
- **Input:** 12-column canonical DataFrame after masking and imputation (`validate_processed_data(..., stage="imputed")` or `"masked"`).
- **Tabular Feature Construction (`build_ml_features(df, config)`):**
  - To match Member 4's 24-hour lookback and 1-hour-ahead forecast (`lookback=24`, `horizon=1`) on the **exact same target timestamps**, construct for each `(sensor_id, target_timestamp = t + 1)`:
    - Lagged PM₂.₅ features: `pm25_lag_1` ... `pm25_lag_24` (from `t, t-1, ..., t-23`), plus optional rolling summary stats (`mean_24h`, `std_24h`) if configured.
    - Meteorological covariates at forecast origin `t` (or lagged summaries): `temperature_c`, `relative_humidity_pct`, `wind_speed_mps`, `wind_direction_deg`.
    - Static geographic features: `latitude`, `longitude`, `altitude_m`.
    - **Target:** `y = pm25(sensor_id, t + 1)`, retaining `target_observed = raw_pm25_observed(sensor_id, t + 1)` and `target_artificially_masked` for eligibility filtering.
- **No-Imputation (`none`) Handling:** Under `drop_missing_pm25_rows`, drop any sample whose 24h lag window or target contains `NaN` (aligned identically with Member 4's sequence dropping).

### 4.2 Model Architectures & Paper Hyperparameter Grids
Implement in `src/models/classical.py` behind `train_rf(X_train, y_train, config)` and `train_xgboost(X_train, y_train, config)`:

- **Random Forest (`sklearn.ensemble.RandomForestRegressor`):**
  - `n_estimators`: `[50, 100, 200, 300, 500, 800, 1000, 2000]` (paper best: `300`)
  - `max_depth`: `[5, 10, 20, 30, 40, None]` (paper best: `40`)
  - `min_samples_split`: `[2, 5, 10, 20]` (paper best: `2`)
  - `min_samples_leaf`: `[1, 2, 4, 8, 10]` (paper best: `4`)
  - Total: `8 × 6 × 4 × 5 = 960` combinations × 5-fold CV = `4,800` fits/condition.
- **XGBoost (`xgboost.XGBRegressor`):**
  - `n_estimators`: `[50, 100, 200, 300, 500, 800, 1000, 2000]` (paper best: `2000`)
  - `learning_rate`: `[0.001, 0.005, 0.01, 0.05, 0.1, 0.2]` (paper best: `0.05`)
  - `max_depth`: `[3, 6, 9, 12]` (paper best: `12`)
  - `subsample`: `[0.6, 0.7, 0.8, 1.0]` (paper best: `0.8`)
  - `colsample_bytree`: `[0.6, 0.7, 0.8, 1.0]` (paper best: `1.0`)
  - `gamma`: `[0, 0.1, 0.25, 0.5]` (paper best: `0`)
  - `reg_lambda`: `[1, 10, 20, 50, 100]` (paper best: `1`)
  - Total: `61,440` combinations × 5-fold CV = `307,200` fits/condition.
- **Optimization & Early Stopping:**
  - Scoring: `neg_root_mean_squared_error` via 5-fold CV (`TimeSeriesSplit` if chronological, `KFold` if random, restricted strictly to training split).
  - XGBoost early stopping (`early_stopping_rounds`, e.g., `20` on an internal validation fold) enabled via config.
- **Staged Compute Strategy for XGBoost:**
  - Preserve the **exact 61,440-combo grid** in `configs/models.yaml` (`mode: "exhaustive"`).
  - Provide a documented `mode: "staged"` option (e.g., `HalvingGridSearchCV` or 2-stage coarse-to-fine over the exact candidate sets, plus `tree_method="hist"`, `device="cuda"` on RTX 3050) so Member 3 can run fast integration/validation before executing full runs.

### 4.3 Member 3 Workflow

```mermaid
flowchart LR
    A[Canonical / Imputed Data] --> B[Split Train / Test]
    B --> C[build_ml_features<br/>24h lags + meteo + geo]
    C --> D[Filter y_true:<br/>pm25_observed == True]
    D --> E[5-Fold CV Grid Search<br/>RF: 960 | XGB: 61,440]
    E --> F[Refit Best Estimator<br/>on Full Train]
    F --> G[predict_model on Test]
    G --> H[Save Predictions CSV<br/>+ Best Params JSON]
```

---

## 5. Member 4 Implementation Plan (CNN, Stacked BiLSTM, LSTM-AM)

### 5.1 Sequence Construction & Tensor Dimensions
Implement `build_sequences(df, lookback=24, horizon=1, config)` in `src/models/sequences.py`:
- Sort strictly by `["sensor_id", "timestamp"]`.
- For each sensor independently, slide a `24`-hour window `[t-23, ..., t]` to predict `pm25` at `target_timestamp = t + 1` (`horizon=1`).
- **Contiguity guard:** Verify `timestamp[t+1] - timestamp[t-23] == 24h` (no skipped timestamps inside a window) and **never** allow windows to cross sensor boundaries or train/validation/test split boundaries.
- **Tensor shapes:** `X` of shape `(N, 24, 8)` with feature order `[pm25, temperature_c, relative_humidity_pct, wind_speed_mps, wind_direction_deg, latitude, longitude, altitude_m]`; `y` of shape `(N,)`; `meta` DataFrame with `["timestamp", "target_timestamp", "sensor_id", "pm25_observed", "split"]`.
- **Feature scaling:** Fit `StandardScaler` (or `MinMaxScaler`, configurable) **on training windows only**, then transform validation and test windows.

### 5.2 Model Architectures (Exact Paper Specs)
Implement `build_cnn`, `build_lstm`, and `build_lstm_attention` in `src/models/cnn.py`, `src/models/lstm.py`, `src/models/lstm_attention.py`:

1. **CNN (`cnn.py`):**
   - `Conv1D(filters=64, kernel_size=5, activation="relu")` → `MaxPooling1D(pool_size=2)` → `Dropout(0.3)` → `Flatten` → `Dense(32, activation="relu")` → `Dense(1)`.
   - Optimizer: `Adam(lr=1e-4)`, `batch_size=64`, `max_epochs=200`, `early_stopping(patience=10)`.
2. **Paper-Labelled LSTM = Stacked BiLSTM (`lstm.py`):**
   - `BiLSTM(64, return_sequences=True)` → `Dropout(0.3)` → `BiLSTM(32, return_sequences=False)` → `Dropout(0.3)` → `Dense(1, kernel_regularizer=L2(0.01))`.
   - Optimizer: `Adam(lr=1e-3)`, `batch_size=16`, `max_epochs=200`, `early_stopping(patience=10)`.
3. **LSTM-AM (`lstm_attention.py`):**
   - Paper Table 7 lists: `BiLSTM(64)` → `Attention` → `Reshape(64)` → `BiLSTM(32)` → `Dropout(0.3)` → `Dense(1)` (with `Adam(lr=1e-3)`, `batch_size=16`, `max_epochs=200`, `patience=10`).
   - **Documented ambiguity:** Prose/diagram vs. Table 7 differ on attention/reshape placement. Implement Table 7's ordering as default (`variant="table7"`): `BiLSTM(64, return_sequences=True)` (`(B, 24, 128)`) → temporal self-attention / Bahdanau-style attention → projection/reshape to `(B, T', 64)` → `BiLSTM(32)` → `Dropout(0.3)` → `Dense(1)`, with optional `variant="post_bilstm32"` for sensitivity verification.

### 5.3 Log Transformation & Duan's Smearing Estimator
- For the Table 8 skewed vs. log comparison (and configurable transform flag):
  - **Forward:** `z = np.log(y + offset)` (default `offset = 1.0`, i.e., `log1p`, configurable in `configs/models.yaml`).
  - **Inverse + Duan Smearing (fit on training residuals ONLY):**
    $$\hat{y}_{\text{orig}} = \exp(\hat{z}) \cdot \left(\frac{1}{n_{\text{train}}} \sum_{i=1}^{n_{\text{train}}} \exp(z_i - \hat{z}_i)\right) - \text{offset}$$
  - Always evaluate final `MAE`, `RMSE`, `R²` on the **original PM₂.₅ scale (µg/m³)**.

### 5.4 Member 4 Workflow & Compute Notes

```mermaid
flowchart LR
    A[Canonical / Imputed Data] --> B[Split Train / Val / Test]
    B --> C[build_sequences<br/>24h lookback -> t+1]
    C --> D[Fit Scaler + Log/Duan<br/>on Train Only]
    D --> E[Train CNN / BiLSTM / LSTM-AM<br/>CUDA RTX 3050 | EarlyStop p=10]
    E --> F[Inverse Transform +<br/>Duan Smearing]
    F --> G[Filter y_true:<br/>pm25_observed == True]
    G --> H[Save Predictions CSV,<br/>Checkpoints & Loss Curves]
```

- **GPU/Memory:** `140,352 × 24 × 8 × float32` is `~108 MB`, fitting comfortably in the `6 GB` VRAM of the NVIDIA RTX 3050 Laptop GPU.

---

## 6. Shared Experimental Protocol (Leakage & Alignment Safeguards)

```mermaid
flowchart TD
    W[Wide CSV 140,352 x 26] --> P[Canonical 12-Col Projection<br/>Team-agreed PM2.5 rule]
    P --> S[Train / Val / Test Split<br/>Before Kriging & Scaling]
    S --> M[generate_missing_mask<br/>90%, 60%, 30% + shared seed]
    M --> I[Member 2 Imputation<br/>none, mean, knn, kriging<br/>Kriging fit on Train only or per_timestamp_ols]
    I --> M3[Member 3: RF & XGBoost]
    I --> M4[Member 4: CNN, BiLSTM, LSTM-AM]
    M3 --> E[Shared Evaluator<br/>Align by sensor_id + target_timestamp<br/>Eval ONLY pm25_observed == True]
    M4 --> E
```

1. **Ground-Truth Eligibility:** `pm25_observed` is immutable. Evaluation (`evaluate_predictions`) **must** join predictions against the unmasked raw canonical table on `(sensor_id, target_timestamp)` and filter strictly to `pm25_observed == True`. Never evaluate against imputed PM₂.₅ values.
2. **Mask Sharing:** Generate one `mask = generate_missing_mask(raw_df, availability, seed, cfg)` per `(availability, seed)` and pass it unchanged to all 5 models.
3. **Kriging Leakage Prevention:** Under `variogram_fitting="pooled_empirical_ols"`, run `impute_kriging` **separately on train vs. test** (fitting variogram on train only) OR switch to `variogram_fitting="per_timestamp_ols"`.
4. **Target Alignment Across Conditions:** Because `none` drops incomplete windows and `mean`/`knn`/`kriging` leave different residual `NaN` counts at 30% availability, `n_samples` must be recorded in `metrics.csv`, and paired statistical comparisons must align on the intersection of `(sensor_id, target_timestamp)`.
5. **Reproducibility:** Centralize deterministic seeding in `src/common/seeds.py` (`random`, `numpy`, `torch`, `sklearn`/`xgboost`).

---

## 7. Experiment Matrix & Execution Strategy

- **Primary Matrix:** `3` availability levels (`0.9`, `0.6`, `0.3`) × `4` imputation methods (`none`, `mean`, `knn`, `kriging`) × `5` models (`rf`, `xgboost`, `cnn`, `lstm`, `lstm_am`) = **60 primary cells**.
- **Secondary Matrix (Paper Table 8):** `5` models × `2` target scales (`raw`, `log_duan`) under `none` imputation = **10 cells** (5 overlap with primary `none`).
- **Statistical Matrix (Paper Table 12):** `5` repeated runs (different seeds) for `lstm` at `0.9` availability across all `4` imputation methods = **20 runs** (plus Friedman + Wilcoxon/Nemenyi tests in `src/evaluation/statistics.py`).
- **Run ID & Output Convention:**
  - `run_id = "{model}__{imputation}__avail{int(avail*100)}__scale-{scale}__seed{seed}"`
  - Predictions: `outputs/predictions/{run_id}.csv` (contract Section 8.1 schema, gitignored)
  - Metrics: `outputs/metrics/experiment_metrics.csv` (contract Section 8.2 schema, append/upsert idempotently by `run_id`)
  - Checkpoints/logs: `outputs/logs/{run_id}.json` (gitignored)
- **Resumability:** `scripts/run_experiments.py` checks for existing valid `{run_id}.csv` + `{run_id}.json` before running; `--overwrite` forces re-run; `--dry-run` validates the matrix.

---

## 8. File-by-File Implementation Map

| File | Owner | Purpose |
|---|---|---|
| `configs/models.yaml` | Coordinator | RF/XGB grids, CNN/BiLSTM/LSTM-AM hyperparameters, log-transform & split config |
| `configs/experiments.yaml` | Coordinator | 60-cell matrix, Table 8 transform matrix, Table 12 stat-test seeds |
| `src/common/config.py` | Coordinator | Extend `load_config()` to merge `models.yaml` and `experiments.yaml` |
| `src/common/seeds.py` | Coordinator | Deterministic seed setter (`python`, `numpy`, `torch`) |
| `src/common/logging.py` | Coordinator | Structured JSON/console run logger |
| `src/data/canonicalize.py` | Coordinator | `wide_to_canonical(wide_df, config)` projecting 26 cols → 12 cols |
| `src/models/classical.py` | Member 3 | `build_ml_features`, `train_rf`, `train_xgboost`, `predict_model` |
| `src/models/sequences.py` | Member 4 | `build_sequences`, scaler & log/Duan helpers |
| `src/models/cnn.py` | Member 4 | `build_cnn`, training loop & checkpointing |
| `src/models/lstm.py` | Member 4 | `build_lstm` (stacked BiLSTM) |
| `src/models/lstm_attention.py` | Member 4 | `build_lstm_attention` (LSTM-AM) |
| `src/evaluation/metrics.py` | Coordinator | `evaluate_predictions` (MAE, RMSE, R², alignment & eligibility checks) |
| `src/evaluation/statistics.py` | Coordinator | Friedman + Wilcoxon & Nemenyi post-hoc tests |
| `scripts/run_experiments.py` | Coordinator | Resumable matrix orchestrator |
| `scripts/evaluate.py` | Coordinator | Aggregates `outputs/metrics/experiment_metrics.csv` & paper comparison tables |
| `tests/test_classical.py` | Member 3 | Feature alignment, RF/XGB smoke tests, CV isolation |
| `tests/test_deep_learning.py` | Member 4 | Tensor shapes `(N, 24, 8)`, no future leakage, CNN/BiLSTM/LSTM-AM smoke tests |
| `tests/test_evaluation.py` | Coordinator | Metric correctness, `pm25_observed` filtering, Duan smearing |
| `tests/test_integration.py` | Coordinator | End-to-end 12-condition synthetic smoke pipeline across all 5 models |

---

## 9. Testing and Validation Strategy

1. **Unit tests (mocked/synthetic, fast):**
   - `test_classical.py`: verify `build_ml_features` lag alignment (`t+1` target never in `X`), no-imputation row dropping, RF/XGB `predict_model` shapes and schema.
   - `test_deep_learning.py`: verify `build_sequences` `(N, 24, 8)` shape, zero cross-sensor/cross-split windows, CNN/BiLSTM/LSTM-AM forward/backward pass, Duan smearing recovery.
   - `test_evaluation.py`: verify imputed `pm25_observed == False` rows are excluded from `MAE`/`RMSE`/`R²`, and `(sensor_id, target_timestamp)` alignment catches shuffled rows.
2. **End-to-end synthetic integration (`tests/test_integration.py`):**
   - Run all 5 models × 4 imputations × 3 availabilities on `data/synthetic/synthetic_pm25_90d.csv` with `1–2` epochs / minimal grids to verify zero schema/interface mismatches before real-data runs.

---

## 10. Parallel Work Allocation & Git Workflow

```mermaid
flowchart LR
    C[Coordinator / krishna<br/>Freeze Protocol + Shared Eval] --> M3[Member 3 Branch<br/>classical.py + test_classical.py]
    C --> M4[Member 4 Branch<br/>sequences/cnn/lstm/lstm_am + test_dl.py]
    M3 --> PR1[PR to integration branch]
    M4 --> PR2[PR to integration branch]
    PR1 --> INT[Integration Tests<br/>60-Cell Matrix + Evaluation]
    PR2 --> INT
```

- **Single-owner rule:** Only the Coordinator modifies `src/common/*`, `src/evaluation/*`, `configs/experiments.yaml`, and `scripts/run_experiments.py` to prevent merge conflicts.
- **Branching:** Members 3 and 4 branch off the approved checkpoint on `krishna` (e.g., `member3-classical`, `member4-deep-learning`) and open PRs into the integration branch. **Do not merge into `main`** until full integration tests pass.

---

## 11. Dependency and Compute Requirements

- **To add to `requirements.txt` and `pyproject.toml`:**
  - `xgboost` (for Member 3)
  - `torch==2.11.0+cu128` (already installed in environment; pin `torch` cleanly) or `tensorflow==2.14.0` if team chooses Keras
- **Compute estimates (140,352 rows, RTX 3050 6GB + CPU):**
  - **RF:** ~2–5 min per condition (960 combos × 5 folds, `n_jobs=-1`).
  - **XGBoost:** Staged/GPU-hist ~3–10 min per condition; full 61,440-combo exhaustive grid would require multi-hour/multi-day compute per condition without staging.
  - **CNN / BiLSTM / LSTM-AM:** ~1–4 min per condition on RTX 3050 6 GB (`<= 200` epochs, early stopping patience `10`).

---

## 12. Ordered Implementation Milestones

| Milestone | Owner | Concrete Tasks | Acceptance Criteria |
|---|---|---|---|
| **M0: Protocol Freeze** | All | Sign off on PM₂.₅ projection, DL framework (PyTorch vs TF), split rule, feature layout, XGB staging | Decisions recorded in `configs/models.yaml` & `configs/experiments.yaml` |
| **M1: Shared Scaffolding** | Coordinator | Implement `wide_to_canonical`, `seeds.py`, `logging.py`, `evaluation/metrics.py`, `models.yaml`, `experiments.yaml` | `test_evaluation.py` passes; `load_config()` validates all 5 YAMLs |
| **M2: Member 3 Core** | Member 3 | Implement `build_ml_features`, `train_rf`, `train_xgboost`, `predict_model`, `test_classical.py` | All `test_classical.py` tests pass; synthetic smoke run produces valid predictions CSV |
| **M3: Member 4 Core** | Member 4 | Implement `build_sequences`, `cnn.py`, `lstm.py`, `lstm_attention.py`, Duan smearing, `test_deep_learning.py` | All `test_deep_learning.py` tests pass; CUDA training smoke run succeeds |
| **M4: Synthetic E2E** | Coordinator | Run `test_integration.py` across all 5 models × 4 imputations × 3 availabilities on synthetic data | All 60 synthetic cells complete and produce `experiment_metrics.csv` |
| **M5: Real-Data Matrix** | All | Execute 60 primary + 10 Table 8 + 20 Table 12 runs on `edmonton_pm25_aqms_2023_2024_wide.csv` | All 85+ unique runs complete; Friedman + post-hoc tests & paper comparison table generated |

---

## 13. Definition of Done

- **Member 3:** `src/models/classical.py` and `tests/test_classical.py` pass; RF & XGBoost use paper grids, 5-fold CV confined to train, early stopping on XGBoost, and emit contract-compliant prediction CSVs.
- **Member 4:** `src/models/{sequences,cnn,lstm,lstm_attention}.py` and `tests/test_deep_learning.py` pass; `(N, 24, 8)` windows verified leak-free; BiLSTM stack & LSTM-AM ordering documented; checkpoints, loss curves, and prediction CSVs saved.
- **Team Integration:** All 60 primary + Table 8 + Table 12 runs complete on real Edmonton data; metrics computed on original µg/m³ scale against `pm25_observed == True` targets only; all assumptions documented.

---

## 14. Risks and Mitigation Plan

| Risk | Impact | Mitigation |
|---|---|---|
| Unfiltered `24491` Channel B spikes (`~3,335 µg/m³`) distort RMSE/R² | **High** | Run agreed primary channel rule + documented A/B QC sensitivity check |
| `1224` `37.8%` missing wind drops `52583`/`53221` rows under complete-case DL/RF | **High** | Decide explicit covariate-`NaN` policy in M0 and log `n_samples` per sensor |
| `pooled_empirical_ols` Kriging leaks test semivariances | **High** | Fit Kriging variogram on training split only or use `per_timestamp_ols` |
| XGBoost 61,440-combo grid stalls execution | **High** | Implement `staged` search + GPU `hist` while keeping exact grid in config |
| Evaluation population differs across `none` vs. `mean`/`knn`/`kriging` | **Medium** | Report `n_samples` and compare paired metrics on intersected `(sensor_id, target_timestamp)` |
