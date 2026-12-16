# Member 3 Handover — Traditional ML (Random Forest & XGBoost)

**Branch:** `member3-classical` (branched from `krishna` `b8d5501`)  
**Module:** [`src/models/classical.py`](../src/models/classical.py)  
**Tests:** [`tests/test_classical.py`](../tests/test_classical.py)

---

## 1. Implemented Interfaces
- `train_rf(X_train, y_train, config) -> tuple[RandomForestRegressor, dict]`
- `train_xgboost(X_train, y_train, config) -> tuple[XGBRegressor, dict]`
- `predict_model(model, X) -> np.ndarray`
- `run_classical_condition(raw_df, mask, *, model_name, imputation_method, availability, config, seed, split_series, scale) -> tuple[preds_df, metrics_df, train_meta]`

Tabular features and targets are built via `src.experiments.protocol.build_ml_features` (24h PM₂.₅ lags + origin-hour meteorological and geographic covariates predicting `t + 1`).

## 2. Paper Hyperparameters & Assumptions
- **Random Forest:** Exact paper grid (`960` combinations) with 5-fold CV (`TimeSeriesSplit` for chronological split) and `neg_root_mean_squared_error`.
- **XGBoost:** Exact paper grid (`61,440` combinations) stored in `configs/models.yaml`. Supports `search_mode: "exhaustive"` (faithful full grid) and `"staged"` (deterministic 24-candidate coarse screen, default) with `early_stopping_rounds: 20` and `tree_method: "hist"`.
- **Dependencies added:** `xgboost==3.2.0` (must be added to `requirements.txt` / `pyproject.toml` during integration).

## 3. Runtime & Memory Estimates (140,352 rows)
- **Feature matrix size:** ~`118,126 × 31` `float64` (~`29 MB`).
- **RF (960 combos × 5 folds):** ~`2–5 min` per condition (`n_jobs=-1`).
- **XGBoost (`staged` 24 combos × 5 folds, `hist`):** ~`1–3 min` per condition; `exhaustive` (`307,200` fits) requires multi-hour compute per condition.
