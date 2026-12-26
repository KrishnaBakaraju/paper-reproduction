# Member 3: why XGBoost (log1p) looks worse after removing high targets

Checked on the real data, 90% availability, no imputation, same settings and seed
as the batch run (rerun on Linux, Python 3.12, so values differ slightly).

| Test rows | XGBoost RMSE | RF RMSE |
|---|---:|---:|
| All | 44.09 | 54.05 |
| Target <= 500 | 20.89 | 10.52 |
| Target <= 500 and no input lag > 500 | 7.01 | 8.31 |

- 372 test rows have a normal target but at least one input PM2.5 lag above 500.
- They give 89% of XGBoost's squared error on targets <= 500 (RF: 39%).
- XGBoost predicts above 500 for 16 such targets (maximum 1353). RF never does.

So removing high *targets* leaves high *inputs* in place, and XGBoost follows them.
This is a data-quality effect (sensor spikes), not a code error found by this check.
Only this one case was examined. The main results are unchanged.
