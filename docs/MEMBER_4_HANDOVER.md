# Member 4 Handover — Deep Learning (CNN, Stacked BiLSTM, LSTM-AM)

**Branch:** `member4-deep-learning` (branched from `krishna` `b8d5501`)  
**Modules:** [`src/models/cnn.py`](../src/models/cnn.py), [`src/models/lstm.py`](../src/models/lstm.py), [`src/models/lstm_attention.py`](../src/models/lstm_attention.py), [`src/models/dl_utils.py`](../src/models/dl_utils.py)  
**Tests:** [`tests/test_deep_learning.py`](../tests/test_deep_learning.py)

---

## 1. Implemented Interfaces
- `build_cnn(input_shape, config) -> PM25CNN`
- `build_lstm(input_shape, config) -> PM25BiLSTM` (paper-labelled LSTM implemented as stacked Bidirectional LSTM)
- `build_lstm_attention(input_shape, config) -> PM25LSTMAM`
- `train_pytorch_regressor(...)`, `predict_dl_model(...)`, `run_dl_condition(...)`

Sequence tensors `(N, 24, 8)` are built via `src.experiments.protocol.build_sequences` (`lookback=24`, `horizon=1`) and standardized using training-split statistics only (`fit_sequence_scaler`).

## 2. Paper Hyperparameters & Documented Assumptions
- **Framework:** PyTorch `2.11.0+cu128` with CUDA (`NVIDIA GeForce RTX 3050 6GB Laptop GPU`) rather than TensorFlow `2.14` (native Windows TF >2.10 lacks GPU support).
- **CNN:** `Conv1D(64, k=5, ReLU) -> MaxPool1D(2) -> Dropout(0.3) -> Flatten -> Dense(32, ReLU) -> Dense(1)`, `Adam(lr=1e-4)`, `batch_size=64`, `max_epochs=200`, `patience=10`.
- **BiLSTM (`lstm.py`):** `BiLSTM(64) -> Dropout(0.3) -> BiLSTM(32) -> Dropout(0.3) -> Dense(1, L2=0.01)`, `Adam(lr=1e-3)`, `batch_size=16`, `max_epochs=200`, `patience=10`.
- **LSTM-AM (`lstm_attention.py`):** Defaults to `variant="table7"` (`BiLSTM(64) -> TemporalAttention -> Linear(128->64) -> BiLSTM(32) -> Dropout(0.3) -> Dense(1)`); `variant="post_bilstm32"` is also implemented for sensitivity checks.

## 3. Runtime & Memory Estimates (140,352 rows)
- **Tensor memory:** `~118,126 × 24 × 8 × float32` ≈ `87 MB` (fits comfortably in `6 GB` VRAM).
- **Training time (RTX 3050 GPU):** ~`1–4 min` per condition with early stopping (`patience=10`).
