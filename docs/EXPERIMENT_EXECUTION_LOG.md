# Experiment Execution Log (Stages 3–4)

| Batch / Arm | Command / Scope | Mode | Completed / Total | Runtime | Notes |
|---|---|---|---:|---:|---|
| Compute Benchmark | `1` RF(300), `1` XGB(max12), `2`-ep DL | Benchmark | 5/5 | ~13.7 min | `RF(300)` = `466.26s`; `XGB` = `3.90s`; `CNN` = `19.08s`; `LSTM` = `145.48s`; `LSTM-AM` = `186.62s` |
| Batch 1: `xgboost` | `4` imp × `3` avail (`12` runs) | `staged_exploratory` | 12/12 | ~7.5 min | 8 non-empty, 4 empty (`n=0` at `60%`/`30%`) |
| Batch 2: `cnn` | `4` imp × `3` avail (`12` runs) | `staged_exploratory` | 12/12 | ~14.7 min | 8 non-empty, 4 empty (`n=0`) |
| Batch 3: `rf` | `4` imp × `3` avail (`12` runs) | `staged_exploratory` | 12/12 | ~11.1 min | Resumed seamlessly after server restart (`1` skipped, `11` completed) |
| Batch 4: `lstm` | `4` imp × `3` avail (`12` runs) | `staged_exploratory` | 12/12 | ~49.2 min | `max_epochs=12`, `patience=4`, RTX 3050 CUDA |
| Batch 5: `lstm_am` | `4` imp × `3` avail (`12` runs) | `staged_exploratory` | 12/12 | ~47.5 min | `max_epochs=8`, `patience=3`, RTX 3050 CUDA |
| Sensitivity: Table 8 | `5` models × `none @ 0.9` (`log_duan`) | `staged_exploratory` | 5/5 | ~2.1 min | Stored in `outputs/sensitivity/table8_log/` |
| Sensitivity: `atm_qc` | `5` models × `mean @ 0.9` (`ab_qc`) | `staged_exploratory` | 5/5 | ~16.6 min | Stored in `outputs/sensitivity/qc/` |
| Sensitivity: Strategy A | `5` models × `mean @ 0.9` (`meteo=none`) | `staged_exploratory` | 5/5 | ~17.2 min | Stored in `outputs/sensitivity/meteo_none/` (`n=18,296`) |
| Stage 4 Re-evaluation | Common-target, 3-pop QC, sensor-blocked stats, 10 plots | Audit | 1/1 | ~20s | See `docs/STAGE_4_CRITICAL_AUDIT.md` |
| **Total Primary Matrix** | **60/60 conditions** | **`staged_exploratory`** | **60/60** | **9,004.4s (~150.1 min)** | All predictions, logs, and metrics persisted |
