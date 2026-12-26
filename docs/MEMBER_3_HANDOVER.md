# Member 3 Handover — Random Forest and XGBoost

Member 3's independent pipeline is in `src/classical.py` and uses only
the shared schema, masking, and imputation modules. It does not import Member 4
model code.

## Agreed implementation assumptions

- 24 hourly observations per input; predict the following hour.
- Flatten each 24-by-8 feature window for RF/XGBoost, using the features in
  `configs/classical.yaml`.
- One global chronological 80/20 split by target timestamp.
- The standard experiment function supports five expanding, time-ordered CV
  folds inside the 80% training period. The batch run below skips CV.
- XGBoost early stopping uses a later validation slice from training data only.
- Fit `log1p(PM2.5)` and back-transform with a Duan smearing factor estimated
  from training data only. Final predictions and metrics use original units.
- If Kriging is selected, pooled variogram fitting is changed to per-timestamp
  fitting so its training-window imputations do not use test-period semivariances.
- The wide-data adapter uses the mean of both finite, non-negative ATM A/B
  channels only when both observation flags are true. This remains provisional.
- Mask and model seed default to 42.

## Small run and full tuning

Use the synthetic software-check dataset for integration only:

```powershell
python scripts/run_classical_experiments.py --smoke
```

The script limits synthetic input to 240 hours per sensor and uses eight trees
per model by default, using mean imputation so the small run retains enough
complete causal windows. Synthetic output is not research evidence. Normal runs
require `--dataset <csv>`. Use `--tune` only when prepared for the full,
expensive paper-reported grids.

Each run writes `predictions.csv`, `metrics.csv`, `cv_results.csv`, and
`run_manifest.json`. Predictions use the contract's 11-column schema and are
restricted to genuine, unmasked test targets.

## Real-data batch run and deviations

Run the requested real-data Member 3 matrix with:

```powershell
python scripts/run_classical_batch.py
```

The batch covers 90%, 60%, and 30% availability for `none`, `mean`, `knn`, and
`kriging` with `log1p`, plus the three no-imputation cases on the original
target scale. It uses seed 42, RF with 100 trees/depth 20/minimum leaf 4/sqrt
features, and XGBoost with 500 trees/depth 8/learning rate 0.05/subsample 0.8
and `hist`; both use `n_jobs=-1`.

These are deliberately smaller settings than the paper-reported best settings,
and the five-fold CV/grid search was skipped to keep the run bounded. **The
paper's grid was not run.** XGBoost early stopping, when applied, uses a
chronologically later validation slice drawn only from the training partition.
For `none`, missing lag values are passed through as NaNs to the native
missing-value handling in both tree implementations; nothing is imputed. For
the other methods, any residual missing predictors after the configured
imputation are handled the same way. This avoids discarding nearly all windows
at low availability and does not fabricate replacement values.
Every completed case writes predictions, metrics, an empty `cv_results.csv`,
and a completion manifest under
`outputs/classical_experiments/real_seed_42/`. Completed matching cases are
skipped on rerun; incomplete cases are rerun. The combined metrics and row
counts are written to `summary.csv`.

In the summary, `training rows` counts retained, unmasked training targets
before XGBoost's training-only early-stopping split; `test rows` counts retained
test targets; `rows dropped` counts candidate target windows not retained due
to unavailable genuine targets or unusable input windows.

## Saved real-data results

The primary results below reproduce [`summary.csv`](../outputs/classical_experiments/real_seed_42/summary.csv);
that file is unchanged by the outlier sensitivity analysis. Metrics are in
original PM2.5 units. `log` indicates whether the target was fit with `log1p`.

| model | availability | method | log | MAE | RMSE | R2 | training rows | test rows | rows dropped |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| rf | 0.9 | none | yes | 5.713576 | 54.027074 | 0.115575 | 98204 | 26223 | 4733 |
| xgboost | 0.9 | none | yes | 4.711592 | 44.702503 | 0.394517 | 98204 | 26223 | 4733 |
| rf | 0.9 | mean | yes | 5.663789 | 54.226824 | 0.109023 | 98204 | 26223 | 4733 |
| xgboost | 0.9 | mean | yes | 4.882090 | 49.103669 | 0.269423 | 98204 | 26223 | 4733 |
| rf | 0.9 | knn | yes | 5.625031 | 54.259815 | 0.107939 | 98204 | 26223 | 4733 |
| xgboost | 0.9 | knn | yes | 4.905529 | 49.862591 | 0.246666 | 98204 | 26223 | 4733 |
| rf | 0.9 | kriging | yes | 5.676362 | 54.270480 | 0.107588 | 98204 | 26223 | 4733 |
| xgboost | 0.9 | kriging | yes | 4.946623 | 49.884224 | 0.246012 | 98204 | 26223 | 4733 |
| rf | 0.6 | none | yes | 6.356317 | 54.320030 | 0.105958 | 65521 | 26223 | 4733 |
| xgboost | 0.6 | none | yes | 5.654751 | 49.946755 | 0.244120 | 65521 | 26223 | 4733 |
| rf | 0.6 | mean | yes | 6.112664 | 54.863734 | 0.087971 | 65521 | 26223 | 4733 |
| xgboost | 0.6 | mean | yes | 5.562871 | 53.534468 | 0.131630 | 65521 | 26223 | 4733 |
| rf | 0.6 | knn | yes | 5.850217 | 54.988779 | 0.083809 | 65521 | 26223 | 4733 |
| xgboost | 0.6 | knn | yes | 5.808524 | 52.569381 | 0.162656 | 65521 | 26223 | 4733 |
| rf | 0.6 | kriging | yes | 5.923969 | 54.918885 | 0.086136 | 65521 | 26223 | 4733 |
| xgboost | 0.6 | kriging | yes | 5.671505 | 53.090160 | 0.145984 | 65521 | 26223 | 4733 |
| rf | 0.3 | none | yes | 7.700331 | 55.472502 | 0.067619 | 32595 | 26223 | 4733 |
| xgboost | 0.3 | none | yes | 7.167049 | 53.156436 | 0.143850 | 32595 | 26223 | 4733 |
| rf | 0.3 | mean | yes | 7.695290 | 55.638181 | 0.062041 | 32595 | 26223 | 4733 |
| xgboost | 0.3 | mean | yes | 6.922377 | 54.712938 | 0.092977 | 32595 | 26223 | 4733 |
| rf | 0.3 | knn | yes | 6.336299 | 55.351222 | 0.071691 | 32595 | 26223 | 4733 |
| xgboost | 0.3 | knn | yes | 6.597708 | 54.932995 | 0.085667 | 32595 | 26223 | 4733 |
| rf | 0.3 | kriging | yes | 7.250426 | 55.700854 | 0.059927 | 32595 | 26223 | 4733 |
| xgboost | 0.3 | kriging | yes | 6.572311 | 55.042769 | 0.082009 | 32595 | 26223 | 4733 |
| rf | 0.9 | none | no | 7.200600 | 45.912678 | 0.361291 | 98204 | 26223 | 4733 |
| xgboost | 0.9 | none | no | 5.624604 | 46.779293 | 0.336951 | 98204 | 26223 | 4733 |
| rf | 0.6 | none | no | 8.809444 | 51.228832 | 0.204817 | 65521 | 26223 | 4733 |
| xgboost | 0.6 | none | no | 7.470061 | 56.737153 | 0.024622 | 65521 | 26223 | 4733 |
| rf | 0.3 | none | no | 11.728260 | 56.636628 | 0.028075 | 32595 | 26223 | 4733 |
| xgboost | 0.3 | none | no | 9.570805 | 57.712429 | -0.009199 | 32595 | 26223 | 4733 |

## Squared-error contribution for `y_true > 500`

Across the 786,690 saved prediction rows, 1,620 have `y_true > 500`; these
represent 54 unique sensor/timestamp observations, all from sensor `24491`.
The table pools RF and XGBoost predictions over all 15 model-condition cases.
Thus prediction-row and SSE totals count each condition's prediction; they are
not counts of distinct high-PM observations.

| sensor_id | unique high targets | prediction rows above 500 | SSE from rows above 500 | total SSE | high-row share of SSE |
|---|---:|---:|---:|---:|---:|
| 24481 | 0 | 0 | 0.000 | 6,776,439.874 | 0.0000% |
| 24491 | 54 | 1620 | 1,950,527,284.382 | 2,170,219,632.739 | 89.8770% |
| 24513 | 0 | 0 | 0.000 | 4,346,025.421 | 0.0000% |
| 27709 | 0 | 0 | 0.000 | 3,267,829.253 | 0.0000% |
| 52583 | 0 | 0 | 0.000 | 6,210,402.133 | 0.0000% |
| 53143 | 0 | 0 | 0.000 | 4,630,018.391 | 0.0000% |
| 53221 | 0 | 0 | 0.000 | 27,755,977.770 | 0.0000% |
| 53321 | 0 | 0 | 0.000 | 4,703,906.615 | 0.0000% |

Overall, the `y_true > 500` rows account for 87.5496% of pooled squared error.
For sensor `24491`, the high-row share is 93.7653% for RF and 85.7044% for
XGBoost. The model-by-sensor calculations are saved in
[`squared_error_gt500_by_sensor.csv`](../outputs/classical_experiments/real_seed_42/squared_error_gt500_by_sensor.csv).

## Sensitivity metrics excluding `y_true > 500`

The following metrics are recalculated from saved test predictions after
excluding the 54 high-target rows in each case; 26,169 test rows remain per
case. The separate CSV is
[`sensitivity_without_gt500.csv`](../outputs/classical_experiments/real_seed_42/sensitivity_without_gt500.csv).

| model | availability | method | log | MAE | RMSE | R2 |
|---|---:|---|---|---:|---:|---:|
| rf | 0.9 | none | yes | 3.440753 | 10.548671 | 0.677852 |
| xgboost | 0.9 | none | yes | 3.081747 | 20.773536 | -0.249342 |
| rf | 0.9 | mean | yes | 3.382453 | 10.500800 | 0.680769 |
| xgboost | 0.9 | mean | yes | 2.947856 | 17.530090 | 0.110330 |
| rf | 0.9 | knn | yes | 3.341243 | 10.505123 | 0.680506 |
| xgboost | 0.9 | knn | yes | 2.904715 | 16.431837 | 0.218313 |
| rf | 0.9 | kriging | yes | 3.394808 | 10.563992 | 0.676915 |
| xgboost | 0.9 | kriging | yes | 2.972276 | 17.930607 | 0.069212 |
| rf | 0.6 | none | yes | 4.083392 | 11.311847 | 0.629552 |
| xgboost | 0.6 | none | yes | 3.835496 | 22.651321 | -0.485414 |
| rf | 0.6 | mean | yes | 3.810607 | 11.174277 | 0.638507 |
| xgboost | 0.6 | mean | yes | 3.343170 | 12.359062 | 0.557787 |
| rf | 0.6 | knn | yes | 3.538477 | 10.817228 | 0.661240 |
| xgboost | 0.6 | knn | yes | 3.615153 | 11.171882 | 0.638662 |
| rf | 0.6 | kriging | yes | 3.616227 | 10.933204 | 0.653937 |
| xgboost | 0.6 | kriging | yes | 3.462126 | 12.145518 | 0.572936 |
| rf | 0.3 | none | yes | 5.388807 | 12.960477 | 0.513702 |
| xgboost | 0.3 | none | yes | 5.038243 | 15.214922 | 0.329807 |
| rf | 0.3 | mean | yes | 5.381139 | 13.429980 | 0.477831 |
| xgboost | 0.3 | mean | yes | 4.642682 | 12.586095 | 0.541391 |
| rf | 0.3 | knn | yes | 4.013952 | 11.445513 | 0.620745 |
| xgboost | 0.3 | knn | yes | 4.301418 | 11.402335 | 0.623601 |
| rf | 0.3 | kriging | yes | 4.926694 | 12.973203 | 0.512746 |
| xgboost | 0.3 | kriging | yes | 4.275181 | 12.122767 | 0.574535 |
| rf | 0.9 | none | no | 5.658909 | 26.481894 | -1.030293 |
| xgboost | 0.9 | none | no | 4.349855 | 33.605165 | -2.269435 |
| rf | 0.6 | none | no | 7.032025 | 27.346201 | -1.164984 |
| xgboost | 0.6 | none | no | 6.047411 | 41.514295 | -3.989487 |
| rf | 0.3 | none | no | 9.706246 | 28.963737 | -1.428677 |
| xgboost | 0.3 | none | no | 7.534246 | 30.708853 | -1.730158 |

The XGBoost 30%-availability, no-imputation, `log1p` result is valid: its
saved metrics (`MAE=7.167049`, `RMSE=53.156436`, `R2=0.143850`) exactly match
metrics recomputed from its 26,223 saved predictions. Its RMSE is dominated by
the 54 high-target rows; excluding them gives `MAE=5.038243`,
`RMSE=15.214922`, and `R2=0.329807`.

## Per-sensor results and software versions

Full per-sensor table: `docs/member_3_per_sensor_metrics.csv`. The table below is the
unweighted mean over sensors. It is our own summary, not a confirmed
copy of the paper's aggregation.

| model | availability | method | log | MAE | RMSE | R2 |
|---|---:|---|---|---:|---:|---:|
| rf | 0.3 | knn | yes | 6.2167 | 26.3675 | 0.6433 |
| xgboost | 0.3 | knn | yes | 6.4940 | 26.3806 | 0.6355 |
| rf | 0.3 | kriging | yes | 7.1286 | 28.1294 | 0.5336 |
| xgboost | 0.3 | kriging | yes | 6.4575 | 27.0528 | 0.5963 |
| rf | 0.3 | mean | yes | 7.5679 | 28.6327 | 0.4921 |
| xgboost | 0.3 | mean | yes | 6.7982 | 27.2504 | 0.5791 |
| rf | 0.3 | none | no | 11.5447 | 29.5363 | 0.4384 |
| xgboost | 0.3 | none | no | 9.3877 | 29.8809 | 0.4319 |
| rf | 0.3 | none | yes | 7.5729 | 28.0798 | 0.5352 |
| xgboost | 0.3 | none | yes | 7.0348 | 26.3728 | 0.6084 |
| rf | 0.6 | knn | yes | 5.7278 | 25.5269 | 0.6821 |
| xgboost | 0.6 | knn | yes | 5.6961 | 24.5648 | 0.6975 |
| rf | 0.6 | kriging | yes | 5.8016 | 25.6907 | 0.6733 |
| xgboost | 0.6 | kriging | yes | 5.5576 | 24.7039 | 0.7002 |
| rf | 0.6 | mean | yes | 5.9900 | 26.0096 | 0.6561 |
| xgboost | 0.6 | mean | yes | 5.4448 | 24.5511 | 0.7124 |
| rf | 0.6 | none | no | 8.6188 | 25.1292 | 0.6469 |
| xgboost | 0.6 | none | no | 7.2901 | 26.5148 | 0.6316 |
| rf | 0.6 | none | yes | 6.2268 | 25.9718 | 0.6518 |
| xgboost | 0.6 | none | yes | 5.5228 | 23.0935 | 0.7443 |
| rf | 0.9 | knn | yes | 5.4997 | 25.0513 | 0.6972 |
| xgboost | 0.9 | knn | yes | 4.7861 | 22.2045 | 0.7749 |
| rf | 0.9 | kriging | yes | 5.5505 | 25.1065 | 0.6944 |
| xgboost | 0.9 | kriging | yes | 4.8250 | 22.3010 | 0.7705 |
| rf | 0.9 | mean | yes | 5.5380 | 25.1077 | 0.6940 |
| xgboost | 0.9 | mean | yes | 4.7631 | 21.9972 | 0.7745 |
| rf | 0.9 | none | no | 7.0272 | 22.1043 | 0.7354 |
| xgboost | 0.9 | none | no | 5.4783 | 21.7467 | 0.7457 |
| rf | 0.9 | none | yes | 5.5862 | 25.0898 | 0.6938 |
| xgboost | 0.9 | none | yes | 4.5955 | 20.4119 | 0.7933 |

Software versions in Member 3's environment when this report was made
(the saved runs did not record versions themselves):

- python: 3.10.0
- numpy: 2.2.6
- pandas: 2.3.3
- scikit-learn: 1.7.2
- xgboost: 3.1.1

## Update
5-fold CV was run later with the same fixed settings (no grid search): docs/member_3_cv_results.csv. See also docs/MEMBER_3_XGBOOST_CHECK.md.
