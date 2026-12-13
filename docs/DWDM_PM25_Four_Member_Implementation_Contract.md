# Stage 2 – Four-Member Parallel Implementation Contract
## Reproduction of “PM₂.₅ Performance Analysis Under Varying Imputation Strategies for Incomplete Sensor Data”

**Paper:** Rumaisa Chowdhury, Naveed Ejaz & Salimur Choudhury, *Scientific Reports* 16, Article 29970 (2026), DOI: 10.1038/s41598-026-55848-4  
**Project:** DWDM PM₂.₅ research reproduction  
**Purpose:** Coordinate four parallel implementation workstreams while maintaining one reproducible, integrated pipeline.

---

## 1. Project objective and scope

The team will reproduce the paper’s comparison of imputation strategies and forecasting models for incomplete PurpleAir PM₂.₅ sensor data. The implementation should follow the paper where its methods are specified, and explicitly document any details that the paper does not specify clearly.

The initial goal is **faithful reproduction**, not immediate extension. Do not silently replace an unclear paper method with a preferred modern method. Record unresolved choices, agree on them as a team, and label them as implementation assumptions.

### Four-member allocation

| Member | Workstream | Primary responsibility |
|---|---|---|
| 1 | Data acquisition and preprocessing | PurpleAir and AQMS data, sensor metadata, canonical dataset, quality checks |
| 2 | Missingness simulation and imputation | Missingness masks, no-imputation baseline, mean, KNN and Kriging |
| 3 | Traditional machine learning | Random Forest and XGBoost training, tuning and predictions |
| 4 | Deep learning | CNN, BiLSTM-based LSTM and LSTM with attention |

All members must use the same schema, experiment configuration, missingness masks, train/test definitions and prediction-output format.

---

## 2. Paper dataset and reproduction target

### 2.1 Study area and selection

The paper uses outdoor PurpleAir PA-II sensors in Edmonton, Alberta, Canada, covering **1 January 2023 to 31 December 2024**.

The reported selection procedure is:
1. Query an Alberta bounding box: northwest `(53.7137, -113.7110)` and southeast `(53.3734, -113.2639)`.
2. Identify 1,191 sensors in the bounding box.
3. Retain sensors within 5 km of an Air Quality Monitoring Station (AQMS), resulting in 458 sensors.
4. Require at least 90% hourly data coverage, resulting in eight PurpleAir sensors.

### 2.2 Selected sensor-to-AQMS mapping

| PurpleAir sensor ID | AQMS ID / station | Distance |
|---|---|---:|
| 27709 | 1722 – St. Albert | 1.299 km |
| 52583 | 1224 – Edmonton McIntyre | 0.505 km |
| 24481 | 1726 – Edmonton East | 3.980 km |
| 24491 | 1724 – Edmonton McCauley | 3.046 km |
| 24513 | 1724 – Edmonton McCauley | 3.678 km |
| 53143 | 1722 – St. Albert | 2.145 km |
| 53221 | 1224 – Edmonton McIntyre | 2.164 km |
| 53321 | 1724 – Edmonton McCauley | 2.495 km |

### 2.3 Time-series volume

A complete hourly series over the two calendar years contains:
- 2023: 8,760 hours
- 2024 (leap year): 8,784 hours
- Total: **17,544 hourly timestamps per sensor**
- Eight sensors: **140,352 sensor-hour rows**, before accounting for actual missing observations.

The paper does not clearly establish the timezone convention. UTC may be used as a documented engineering convention if necessary, but must not be represented as paper-confirmed.

### 2.4 Features

The paper describes PM₂.₅ and seven additional characteristics:

| Feature | Source |
|---|---|
| PM₂.₅ | PurpleAir |
| Temperature | AQMS hourly data |
| Relative humidity | AQMS hourly data |
| Wind speed | AQMS hourly data |
| Wind direction | AQMS hourly data |
| Latitude | PurpleAir sensor metadata |
| Longitude | PurpleAir sensor metadata |
| Altitude | PurpleAir sensor metadata |

**Important unresolved detail:** The paper describes a 24-hour input sequence and one-hour-ahead prediction, but the exact tensor layout and precise inclusion/arrangement of all sensor PM₂.₅ histories and covariates are not fully unambiguous. Do not hardcode an assumed input shape until the team records and agrees on the interpretation.

---

## 3. Shared repository and engineering conventions

Create one Git repository. Each member works on their assigned files and integrates through reviewed pull requests.

```text
dwdm-pm25-reproduction/
├── README.md
├── pyproject.toml
├── requirements.txt
├── configs/
│   ├── base.yaml
│   ├── data.yaml
│   ├── missingness.yaml
│   ├── models.yaml
│   └── experiments.yaml
├── data/
│   ├── raw/                 # ignored by Git
│   ├── interim/             # ignored by Git
│   ├── processed/           # ignored by Git
│   └── synthetic/           # small interface-test sample
├── src/
│   ├── data/
│   │   ├── download_purpleair.py
│   │   ├── download_aqms.py
│   │   ├── preprocess.py
│   │   └── validate.py
│   ├── missingness/
│   │   ├── masks.py
│   │   ├── imputation.py
│   │   ├── kriging.py
│   │   ├── knn.py
│   │   └── mean.py
│   ├── models/
│   │   ├── classical.py
│   │   ├── cnn.py
│   │   ├── lstm.py
│   │   ├── lstm_attention.py
│   │   └── sequences.py
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── predictions.py
│   │   ├── statistics.py
│   │   └── plots.py
│   └── common/
│       ├── schema.py
│       ├── config.py
│       ├── logging.py
│       └── seeds.py
├── scripts/
│   ├── generate_synthetic.py
│   ├── run_preprocessing.py
│   ├── run_experiments.py
│   └── evaluate.py
├── tests/
│   ├── test_data.py
│   ├── test_missingness.py
│   ├── test_imputation.py
│   ├── test_classical.py
│   ├── test_deep_learning.py
│   ├── test_evaluation.py
│   └── test_integration.py
└── outputs/
    ├── predictions/         # ignored or stored as artifacts
    ├── metrics/
    ├── figures/
    └── logs/
```

### 3.1 Repository rules

- Never commit API keys, credentials, or large raw datasets.
- Add raw, interim and processed data directories to `.gitignore`.
- Commit a small synthetic dataset only for interface and integration tests.
- Pin dependency versions in the project environment.
- Every experiment must save its configuration, random seed, logs and output metrics.
- Use consistent naming, formatting and type conventions.
- Do not rename shared columns or change function signatures without agreement.

### 3.2 Canonical long-format data schema

All members must use the same canonical table:

| Column | Meaning | Suggested type |
|---|---|---|
| `timestamp` | Hourly timestamp | datetime / ISO 8601 |
| `sensor_id` | PurpleAir sensor identifier | string |
| `aqms_id` | Matched AQMS identifier | string |
| `pm25` | PM₂.₅ concentration | float |
| `temperature_c` | Temperature | float |
| `relative_humidity_pct` | Relative humidity | float |
| `wind_speed_mps` | Wind speed | float |
| `wind_direction_deg` | Wind direction | float |
| `latitude` | Sensor latitude | float |
| `longitude` | Sensor longitude | float |
| `altitude_m` | Sensor altitude | float |
| `pm25_observed` | Whether PM₂.₅ was originally observed | boolean |

Missing numeric values must be represented as `NaN`, **not zero**. Keep the original observation mask even after imputation. Do not overwrite raw source data.

### 3.3 Shared configuration

Use one configuration source for all experiments. A provisional starting point:

```yaml
project:
  seed: 42  # engineering default; not confirmed by the paper

data:
  start: "2023-01-01T00:00:00Z"
  end_exclusive: "2025-01-01T00:00:00Z"
  frequency: "1h"
  timezone: "UTC"  # provisional convention; paper timezone is unclear
  sensor_ids:
    - "27709"
    - "52583"
    - "24481"
    - "24491"
    - "24513"
    - "53143"
    - "53221"
    - "53321"

forecast:
  lookback_hours: 24
  horizon_hours: 1

experiment:
  availability_levels: [0.9, 0.6, 0.3]  # provisional interpretation
  imputation_methods: ["none", "kriging", "mean", "knn"]
  models: ["rf", "xgboost", "cnn", "lstm", "lstm_am"]
```

The seed value, timezone and availability interpretation above are implementation defaults, not confirmed paper settings. Keep them configurable.

---

## 4. Workstream 1 – Data acquisition and preprocessing

**Owner:** Member 1  
**Files:** `src/data/*`, `configs/data.yaml`, data validation tests and the canonical schema.

### Responsibilities

1. Acquire hourly historical PurpleAir data for the eight selected sensors and study period.
2. Acquire the corresponding hourly AQMS observations for the matched stations.
3. Collect sensor metadata: sensor ID, latitude, longitude and altitude.
4. Standardize timestamps and units; document timezone and daylight-saving handling.
5. Merge sensor observations with the appropriate AQMS meteorological variables.
6. Preserve missing observations; do not fill missing PM₂.₅ values in this workstream.
7. Produce coverage summaries and validate the final dataset against the canonical schema.
8. Generate the small synthetic dataset needed for early integration.

### Data acquisition references

- PurpleAir historical data download guide: https://community.purpleair.com/t/how-to-get-historical-sensor-data-step-by-step-using-the-data-download-tool/11934
- PurpleAir API overview: https://community.purpleair.com/t/about-the-purpleair-api/7145
- Historical API request/chunking discussion: https://community.purpleair.com/t/loop-api-calls-for-historical-data/4623
- Alberta air-quality data and reports: https://www.alberta.ca/air-quality-data-and-reports
- Alberta environmental monitoring information: https://www.alberta.ca/environmental-monitoring

Historical PurpleAir requests may need to be split into chunks according to averaging period and API limits. The cited community guidance describes a 180-day request limit for one-hour averaging; verify current API behavior before running the full download. Store credentials in environment variables or a local ignored secrets file.

### Deliverables

- Raw PurpleAir files, retained unchanged and excluded from Git.
- Raw AQMS files, retained unchanged and excluded from Git.
- Sensor metadata and sensor-to-AQMS mapping table.
- Processed canonical dataset.
- Per-sensor coverage and missingness report.
- Data validation script and tests.
- Synthetic dataset with the same schema for integration testing.

### Acceptance criteria

- All eight selected sensor IDs are represented.
- AQMS joins and sensor metadata are traceable.
- Hourly timestamps, units and timezone convention are documented.
- Coverage is computed from actual observations, not assumed.
- Missing values remain missing.
- The schema validator passes.
- Raw files are not modified by preprocessing.

### Validation and coverage clarification

- `pm25_observed` always represents original source-data availability and must never be overwritten during artificial masking or imputation.
- Schema validation and coverage reporting support pipeline stages (`raw`, `masked`, `imputed`) without changing the 12-column canonical schema; in `imputed`, residual missingness (`pm25_observed=True` with `pm25` as `NaN`) must not automatically be labelled as artificial masking.

---

## 5. Workstream 2 – Missingness simulation and imputation

**Owner:** Member 2  
**Files:** `src/missingness/*`, `configs/missingness.yaml`, missingness and imputation tests.

### Responsibilities

1. Generate reproducible missingness masks at the agreed availability levels.
2. Apply the same mask to all model families for a given experiment condition.
3. Implement the no-imputation baseline.
4. Implement mean imputation.
5. Implement KNN imputation using sensor geographic distance.
6. Implement the paper’s Kriging-based spatial imputation approach as closely as the available description permits.
7. Preserve the original observation mask and distinguish observed from imputed values.
8. Produce imputed datasets and diagnostic summaries.

### Methods described in the paper

**No-imputation baseline:** The paper describes using the original dataset with missing values removed to create a complete dataset. The precise deletion scope and whether complete cases are defined across all features, sensors or target rows are unclear. Record the chosen interpretation before implementation.

**Mean imputation:** For a missing PM₂.₅ value, use the mean for the same hour/day across sensors with available observations. The paper states that at least 50% of sensors must have known values for the estimate to be used. Confirm the exact grouping key (hour-of-day versus matching timestamp) before coding.

**KNN imputation:** Use Haversine distance to identify the `k` nearest sensors and a distance-weighted average of their available PM₂.₅ values. The paper does not clearly specify `k`, the weighting formula, or tie/zero-distance handling. These must be documented as unresolved reproduction parameters until verified.

**Kriging:** Estimate missing spatial values using an empirical variogram and a spatial covariance/weighting system. The paper describes the approach as spatiotemporal, but does not fully specify the variogram family, neighborhood, fitting strategy, coordinate projection, or whether estimation is performed independently at each time step. Do not silently assume a particular Kriging variant or variogram model.

### Critical availability terminology discrepancy

The paper’s Methods section refers to **30%, 60% and 90% missing data**, while its Results text and tables label conditions as **90%, 60% and 30% data available**. These are not equivalent.

For provisional reproduction, interpret the Results tables as **90%, 60% and 30% data availability**, because the results describe reducing the initially selected data availability. Record this as an unresolved discrepancy and do not label 30% available as 30% missing.

### Acceptance criteria

- A mask can be regenerated exactly from its configuration and seed.
- Availability is measured and reported clearly.
- All model families receive the same mask for the same experiment.
- Observed PM₂.₅ values are never overwritten by imputation.
- `pm25_observed` always represents original source-data availability; artificial masking must be tracked separately via Member 2's mask DataFrame (`generate_missing_mask` / `apply_missing_mask`) and retained by Member 2 for experiment diagnostics.
- Imputed values are identifiable and do not become ground-truth targets.
- Each imputation method has unit tests for edge cases and missing-neighbor conditions.
- Every undocumented algorithm parameter is recorded as an explicit assumption.

---

## 6. Workstream 3 – Traditional machine learning

**Owner:** Member 3  
**Files:** `src/models/classical.py`, relevant configuration and tests.

### Models

- Random Forest (RF)
- XGBoost

### Paper-reported RF grid

| Parameter | Candidate values | Paper-reported best |
|---|---|---:|
| `n_estimators` | 50, 100, 200, 300, 500, 800, 1000, 2000 | 300 |
| `max_depth` | 5, 10, 20, 30, 40, None | 40 |
| `min_samples_split` | 2, 5, 10, 20 | 2 |
| `min_samples_leaf` | 1, 2, 4, 8, 10 | 4 |

### Paper-reported XGBoost grid

| Parameter | Candidate values | Paper-reported best |
|---|---|---:|
| `n_estimators` | 50, 100, 200, 300, 500, 800, 1000, 2000 | 2000 |
| `learning_rate` | 0.001, 0.005, 0.01, 0.05, 0.1, 0.2 | 0.05 |
| `max_depth` | 3, 6, 9, 12 | 12 |
| `subsample` | 0.6, 0.7, 0.8, 1.0 | 0.8 |
| `colsample_bytree` | 0.6, 0.7, 0.8, 1.0 | 1.0 |
| `gamma` | 0, 0.1, 0.25, 0.5 | 0 |
| `reg_lambda` | 1, 10, 20, 50, 100 | 1 |

### Training and tuning

The paper describes exhaustive grid search, five-fold cross-validation on the training portion of an 80/20 train-test split, negative RMSE as the optimization criterion, a fixed random seed, and early stopping for XGBoost.

The paper does not clearly specify all split mechanics (for example, whether the split is chronological or randomly shuffled) or the numeric seed. These are unresolved. Do not silently select a split strategy and claim it exactly reproduces the paper.

### Responsibilities and deliverables

- Implement RF and XGBoost behind the shared training interface.
- Use the paper’s reported search spaces.
- Keep hyperparameter tuning confined to training data.
- Save best parameters and CV results.
- Generate predictions in the common output format.
- Provide unit tests and a reproducible run configuration.

### Acceptance criteria

- Both models train on the agreed feature representation.
- The same experiment mask and target timestamps are used as the deep-learning workstream.
- Search spaces and selected parameters are logged.
- No test-set information is used during tuning.
- Prediction files conform to the shared schema.

---

## 7. Workstream 4 – Deep learning

**Owner:** Member 4  
**Files:** `src/models/cnn.py`, `lstm.py`, `lstm_attention.py`, `sequences.py`, relevant configuration and tests.

### Shared forecasting setup

- Input lookback: 24 hours.
- Forecast horizon: one hour ahead.
- The exact feature/tensor layout must be agreed and documented before final training.
- Use the same train/test definitions and imputation conditions as the traditional ML workstream.

### CNN architecture reported in the paper

1. Conv1D: 64 filters, kernel size 5, ReLU.
2. MaxPooling1D: pool size 2.
3. Dropout: 0.3.
4. Flatten.
5. Dense: 32 units, ReLU.
6. Dense output: one unit.

Reported settings: Adam learning rate 0.0001, batch size 64, maximum 200 epochs, early stopping patience 10, sequence length 24.

### LSTM architecture reported in the paper

The paper’s model labelled **LSTM** is described as a **stacked Bidirectional LSTM (BiLSTM)** architecture. Do not replace it with a unidirectional LSTM.

1. First Bidirectional LSTM: 64 units.
2. Dropout: 0.3.
3. Second Bidirectional LSTM: 32 units.
4. Dropout: 0.3.
5. Dense output with L2 regularization, λ = 0.01.

Reported settings: Adam learning rate 0.001, batch size 16, maximum 200 epochs, early stopping patience 10, sequence length 24.

### LSTM with attention (LSTM-AM)

The paper describes stacked Bidirectional LSTM layers with an attention mechanism. Table 7 reports a 64-unit BiLSTM, attention, reshape (64), a 32-unit BiLSTM, dropout and dense output. The prose/diagram is not fully consistent about the exact placement of attention and reshape. Record the implemented ordering as an explicit reproduction decision until the paper’s intended structure is resolved.

Reported settings: Adam learning rate 0.001, batch size 16, maximum 200 epochs, early stopping patience 10, sequence length 24.

### Implementation environment reported

The paper reports Python 3.10, Keras and TensorFlow 2.14, with Windows 11 and an NVIDIA RTX 4060 8 GB workstation. The team may use a compatible environment, but should record actual versions and hardware.

### Responsibilities and deliverables

- Implement CNN, paper-labelled LSTM (BiLSTM) and LSTM-AM.
- Implement a shared sequence builder.
- Record architecture summaries and training configurations.
- Save training/validation loss histories and model checkpoints.
- Produce predictions in the common format.
- Add shape, training and inference tests.

### Acceptance criteria

- 24-hour input and one-hour forecast are verified by tests.
- The “LSTM” model is implemented as the paper-described BiLSTM stack.
- CNN and attention model settings are configurable and logged.
- No future observations leak into input sequences.
- Predictions align to the same sensor and target timestamps as RF/XGBoost.

---

## 8. Shared function interfaces

Agree on these interfaces before parallel implementation. Function signatures should be stable; members may add optional keyword arguments only after team agreement.

```python
load_processed_data(path: str) -> pd.DataFrame

validate_processed_data(df: pd.DataFrame) -> None

generate_missing_mask(
    df: pd.DataFrame,
    availability: float,
    seed: int,
    config: dict
) -> pd.DataFrame

apply_missing_mask(
    df: pd.DataFrame,
    mask: pd.DataFrame
) -> pd.DataFrame

impute_pm25(
    df: pd.DataFrame,
    method: str,
    config: dict
) -> pd.DataFrame

build_ml_features(
    df: pd.DataFrame,
    config: dict
) -> tuple[pd.DataFrame, pd.Series]

build_sequences(
    df: pd.DataFrame,
    lookback: int,
    horizon: int,
    config: dict
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]

train_rf(X_train, y_train, config: dict)

train_xgboost(X_train, y_train, config: dict)

build_cnn(input_shape, config: dict)

build_lstm(input_shape, config: dict)

build_lstm_attention(input_shape, config: dict)

predict_model(model, X) -> np.ndarray

evaluate_predictions(
    predictions: pd.DataFrame,
    config: dict
) -> pd.DataFrame
```

The exact return types for model-training functions should be agreed (for example, model object plus metadata). Do not allow each member to invent incompatible interfaces.

### 8.1 Prediction output schema

Every model must write predictions with these columns:

| Column | Meaning |
|---|---|
| `timestamp` | Input/window reference timestamp, if retained |
| `target_timestamp` | Timestamp being predicted |
| `sensor_id` | Target sensor |
| `y_true` | Ground-truth PM₂.₅ |
| `y_pred` | Predicted PM₂.₅ |
| `model` | `rf`, `xgboost`, `cnn`, `lstm`, `lstm_am` |
| `imputation` | `none`, `kriging`, `mean`, `knn` |
| `availability` | Availability fraction |
| `run_seed` | Random seed for the run |
| `split` | `train`, `validation` or `test`, as applicable |
| `scale` | Scale of values; final canonical metrics use original PM₂.₅ scale |

### 8.2 Metrics output schema

| Column | Meaning |
|---|---|
| `model` | Model name |
| `imputation` | Imputation method |
| `availability` | Data availability |
| `run_seed` | Run seed |
| `split` | Evaluation split |
| `MAE` | Mean absolute error |
| `RMSE` | Root mean squared error |
| `R2` | Coefficient of determination |
| `n_samples` | Number of evaluated observations |

---

## 9. Preprocessing, transformation and evaluation

### 9.1 Log transformation

The paper reports log transformation of PM₂.₅ to reduce skewness, followed by inverse exponential transformation and Duan’s Smearing Estimator when returning to the original scale.

The exact log formula, any offset, and exact smearing implementation are not fully specified in the paper. Do not silently assume `log1p`. Record the selected transformation and inverse procedure. Evaluate and report final metrics in original PM₂.₅ units (μg/m³).

### 9.2 Evaluation metrics

Report:
- MAE
- RMSE
- R²

Evaluate predictions only against genuine observed PM₂.₅ ground truth. Imputed values must not be treated as ground truth. Align rows using `sensor_id` and `target_timestamp`, not row order alone. Preserve the paper’s sensor-aware aggregation where it can be implemented from the reported equations.

### 9.3 Leakage and reproducibility safeguards

These are required engineering safeguards:
- Fit transformations and model tuning using training data only.
- Keep the original missingness mask.
- Never use imputed target values as evaluation ground truth.
- Do not allow future values into a 24-hour input window.
- Apply identical masks and target-time definitions across model families.
- Save all configuration values, seeds, software versions and run logs.

The paper’s exact split protocol is not fully clear. These safeguards should be followed while the team documents the chosen split interpretation.

---

## 10. Experiment matrix

The main comparison is:

- Availability conditions: 90%, 60%, 30% (provisional interpretation of Results tables).
- Imputation conditions: no imputation, Kriging, mean, KNN.
- Models: RF, XGBoost, CNN, LSTM, LSTM-AM.

This yields **3 × 4 × 5 = 60 primary model-condition result cells**, before repeated runs.

The paper also reports a separate comparison of skewed versus log-transformed data for the five models under the no-imputation condition (Table 8), giving ten additional model/transform result cells.

Formal statistical testing is reported for LSTM at 90% data availability only.

### Required outputs

- Coverage and missingness summary.
- Imputation diagnostics for each method and availability condition.
- Model predictions in the common schema.
- Metrics CSV for all experiment cells.
- Training logs and best hyperparameters.
- Reproduction comparison against paper Tables 8–12.
- Figures corresponding to the paper’s model/imputation comparisons where feasible.

---

## 11. Statistical analysis

The paper’s Methods section describes five additional independent training runs for LSTM at 90% data availability for each imputation method, using different random seeds, followed by Friedman and post-hoc Wilcoxon signed-rank tests.

However, Table 12 is titled as a Friedman test with **Nemenyi** post-hoc comparisons. This is a discrepancy that must be resolved or explicitly documented.

Reported Table 12 values:
- Friedman p-value: 0.0189 (significant).
- Baseline vs Kriging: p = 0.0173 (significant; Kriging performs better).
- Baseline vs Mean: p = 0.2035 (not significant).
- Baseline vs KNN: p = 0.0681 (not significant).

The wording “additional five runs” is also ambiguous as to whether five is the total number of runs or five runs in addition to an initial run. Record the team’s interpretation and do not present it as certain.

---

## 12. Critical unresolved reproduction decisions

These points must be reviewed in a short team meeting before final experiments.

| Priority | Issue | What must be decided/documented |
|---|---|---|
| Critical | Missingness vs availability labels | Use Results-table availability levels provisionally; document Methods wording conflict |
| Critical | Model input tensor | Specify sensor-wise and feature-wise dimensions and target construction |
| Critical | Train/test split | Establish chronological/random split, validation strategy and CV boundary |
| High | KNN settings | Specify `k`, weighting equation, distance units and edge cases |
| High | Kriging settings | Specify variogram, fitting, neighborhood, projection and temporal handling |
| High | Log transform | Specify exact transform, offset if any, inverse and smearing calculation |
| High | LSTM-AM architecture | Resolve attention/reshape ordering or record a transparent implementation assumption |
| High | Statistical post-hoc test | Resolve Wilcoxon vs Nemenyi discrepancy |
| Medium | Number of runs | Clarify meaning of “additional five” |
| Medium | Timezone | Document timezone and daylight-saving convention |
| Medium | Random seed | Use configurable seed; paper’s numeric seed is not identified |

**Rule:** An implementation assumption is acceptable when necessary, but it must be visible in configuration and the reproduction report. Never describe an assumption as a paper-confirmed fact.

---

## 13. Synthetic-data integration before real-data completion

Do not wait for the full real dataset before integrating the modules.

Member 1 should create a small synthetic dataset with:
- Eight synthetic sensors (for example, `PA_SYN_01` to `PA_SYN_08`).
- 90 days of hourly observations.
- 2,160 timestamps per sensor; 17,280 sensor-hour rows in total.
- The exact canonical column names and data types.
- Plausible numeric ranges and deliberately introduced missing values.
- No claim that synthetic values are research results.

Integration sequence:

1. Member 1 creates and validates the synthetic dataset.
2. Member 2 generates masks and runs all four missingness/imputation conditions.
3. Members 3 and 4 load the same processed/imputed data and train small smoke-test models.
4. All models write predictions using the common prediction schema.
5. The evaluation module computes MAE, RMSE and R² from aligned ground-truth rows.
6. Run the integration test and fix interface mismatches before full real-data experiments.

Synthetic data is for software integration only. Final research results must use the real source data.

---

## 14. Two-week implementation schedule

| Period | Shared milestone | Member 1 | Member 2 | Member 3 | Member 4 |
|---|---|---|---|---|---|
| Day 1 | Repository and interface freeze | Schema + synthetic sample | Review mask interface | Review ML interface | Review sequence/model interface |
| Days 2–3 | Unit tests and synthetic integration | Data loader/validator | Masks + basic imputers | RF/XGB smoke tests | CNN/BiLSTM smoke tests |
| Days 4–6 | Real data ready | Download, merge, audit | Validate on real missingness | Validate feature pipeline | Validate sequence pipeline |
| Days 7–9 | Full experiment execution | Support data issues | Generate masks/imputed data | Run RF/XGB matrix | Run DL matrix |
| Days 10–11 | Evaluation and statistics | Data-quality checks | Imputation diagnostics | Metrics comparison | Training diagnostics |
| Days 12–14 | Reproduction report | Dataset documentation | Method documentation | ML results | DL results; team integration |

The schedule is a planning target. API access, download limits, compute capacity and unresolved paper details may require adjustment.

---

## 15. Final acceptance checklist

### Member 1 – Data
- [ ] Eight selected sensor IDs acquired.
- [ ] AQMS data and station mappings documented.
- [ ] Raw data preserved.
- [ ] Canonical processed dataset created.
- [ ] Coverage and missingness report generated.
- [ ] Schema and validation tests pass.

### Member 2 – Missingness and imputation
- [ ] Reproducible masks for each agreed availability level.
- [ ] Same mask shared across all models per condition.
- [ ] No-imputation, mean, KNN and Kriging implemented.
- [ ] Observed values preserved.
- [ ] Imputed values distinguishable from observations.
- [ ] Unspecified algorithm settings documented.

### Member 3 – Traditional ML
- [ ] RF and XGBoost implemented.
- [ ] Paper-reported grid spaces configured.
- [ ] CV and tuning restricted to training data.
- [ ] Best parameters and logs saved.
- [ ] Prediction output schema satisfied.

### Member 4 – Deep learning
- [ ] CNN implemented.
- [ ] Paper-labelled LSTM implemented as BiLSTM stack.
- [ ] LSTM-AM implemented and ordering documented.
- [ ] 24-hour sequence and one-hour horizon verified.
- [ ] Training histories and configurations saved.
- [ ] Prediction output schema satisfied.

### Team integration
- [ ] All modules run on synthetic data.
- [ ] All models use the same masks and target timestamps.
- [ ] Prediction alignment is validated.
- [ ] Metrics are calculated on original-scale observed targets.
- [ ] Main experiment matrix is complete.
- [ ] Statistical analysis discrepancy is documented.
- [ ] Results are compared against the paper’s reported tables.
- [ ] Reproduction assumptions and deviations are clearly listed.

---

## 16. Paper-reported reference result

The paper reports its best result for **LSTM-AM with Kriging at 90% data availability**:

| Metric | Reported value |
|---|---:|
| R² | 0.9602 |
| MAE | 1.7815 |
| RMSE | 4.5208 |

Use this as a comparison target, not as a guaranteed outcome. Differences may arise from ambiguous implementation details, source-data revisions, random seeds, software versions or split interpretation.

---

## 17. Source references

1. Chowdhury, R., Ejaz, N. & Choudhury, S. “PM₂.₅ Performance Analysis Under Varying Imputation Strategies for Incomplete Sensor Data.” *Scientific Reports* 16, Article 29970 (2026). https://doi.org/10.1038/s41598-026-55848-4
2. Full-text article: https://www.nature.com/articles/s41598-026-55848-4
3. PurpleAir historical data download guide: https://community.purpleair.com/t/how-to-get-historical-sensor-data-step-by-step-using-the-data-download-tool/11934
4. PurpleAir API overview: https://community.purpleair.com/t/about-the-purpleair-api/7145
5. PurpleAir historical API chunking discussion: https://community.purpleair.com/t/loop-api-calls-for-historical-data/4623
6. Alberta air-quality data and reports: https://www.alberta.ca/air-quality-data-and-reports
7. Alberta environmental monitoring: https://www.alberta.ca/environmental-monitoring

---

## 18. Immediate team action

**Start with the shared repository, canonical schema, configuration file and synthetic dataset.** Freeze the shared interfaces and run the complete synthetic integration flow before waiting for the full real-data download. In parallel, hold a short decision meeting to resolve—or explicitly log—the critical paper ambiguities listed in Section 12.
