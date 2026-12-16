"""Bidirectional LSTM with Attention (LSTM-AM) model builder for Member 4.

Explicit Reproduction Assumptions (Section 7 & Section 12 of the contract):
---------------------------------------------------------------------------
The paper's Table 7 lists the layer sequence:
    1. 64-unit Bidirectional LSTM
    2. Attention layer
    3. Reshape to 64
    4. 32-unit Bidirectional LSTM
    5. Dropout
    6. Dense output (1 unit)

Because the paper's prose/diagram and Table 7 leave the exact attention
mechanism, "Reshape to 64" operation, and dropout rate underspecified, this
implementation adopts the following explicit, configurable assumptions:
1. First BiLSTM uses ``return_sequences=True`` (merge_mode='concat'), yielding
   tensor shape ``(batch, lookback, 128)`` (e.g., ``(batch, 24, 128)``) so
   attention operates across the full temporal sequence.
2. Attention uses Keras self-attention ``tf.keras.layers.Attention()([x, x])``
   (dot-product attention over query=x, value=x; configurable to
   ``AdditiveAttention`` via ``attention_type='additive'``), preserving shape
   ``(batch, lookback, 128)``.
3. Because a raw ``Reshape`` from ``(batch, 24, 128)`` to feature width 64
   would alter the temporal sequence length (to 48 steps), the ambiguous
   "Reshape to 64" step is implemented as a trainable linear ``Dense(64)``
   projection (``project_to_64``) applied independently at each timestep,
   producing ``(batch, lookback, 64)`` (e.g., ``(batch, 24, 64)``) for the
   second 32-unit BiLSTM layer.
4. Second BiLSTM uses ``return_sequences=False``, yielding ``(batch, 64)``.
5. Dropout rate defaults to ``0.3`` (matching CNN and LSTM in the paper) and
   ``output_l2_reg`` defaults to ``0.0`` (since L2=0.01 was specified only for
   the LSTM model), both exposed via ``configs/models.yaml``.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import tensorflow as tf

from src.common.config import get_project_root, load_yaml


DEFAULT_LSTM_AM_CONFIG: dict[str, Any] = {
    "bilstm_1_units": 64,
    "attention_type": "dot",
    "projection_units": 64,
    "bilstm_2_units": 32,
    "dropout_rate": 0.3,
    "output_units": 1,
    "output_l2_reg": 0.0,
    "optimizer": "adam",
    "learning_rate": 0.001,
    "loss": "mse",
    "metrics": ["mae", "rmse"],
    "batch_size": 16,
    "epochs": 200,
    "early_stopping_patience": 10,
}


def _validate_input_shape(input_shape: tuple[int, int]) -> tuple[int, int]:
    """Validate that input_shape is a 2-tuple (lookback, n_features) of positive ints."""
    if not isinstance(input_shape, (tuple, list)) or len(input_shape) != 2:
        raise ValueError(
            f"input_shape must be a 2-tuple (lookback, n_features), got {input_shape!r}."
        )
    lookback, n_features = input_shape
    if (
        isinstance(lookback, bool)
        or isinstance(n_features, bool)
        or not isinstance(lookback, int)
        or not isinstance(n_features, int)
        or lookback < 1
        or n_features < 1
    ):
        raise ValueError(
            f"input_shape dimensions must be positive integers, got {input_shape!r}."
        )
    return lookback, n_features


def _resolve_lstm_am_config(config: dict[str, Any] | None) -> dict[str, Any]:
    """Merge hardcoded defaults, configs/models.yaml (if present), and caller overrides."""
    merged = deepcopy(DEFAULT_LSTM_AM_CONFIG)
    models_yaml = get_project_root() / "configs" / "models.yaml"
    if models_yaml.exists():
        loaded = load_yaml(models_yaml)
        yaml_cfg = loaded.get("models", {}).get("lstm_am")
        if isinstance(yaml_cfg, dict):
            merged.update(yaml_cfg)

    if isinstance(config, dict):
        if "models" in config and isinstance(config["models"], dict):
            override = config["models"].get("lstm_am", {})
        elif "lstm_am" in config and isinstance(config["lstm_am"], dict):
            override = config["lstm_am"]
        else:
            override = config
        if isinstance(override, dict):
            merged.update(override)
    return merged


def _build_metrics(metric_names: list[str] | tuple[str, ...]) -> list[Any]:
    """Instantiate Keras regression metrics by canonical name."""
    metrics: list[Any] = []
    for name in metric_names:
        key = str(name).lower()
        if key == "mae":
            metrics.append(tf.keras.metrics.MeanAbsoluteError(name="mae"))
        elif key == "rmse":
            metrics.append(tf.keras.metrics.RootMeanSquaredError(name="rmse"))
        elif key == "mse":
            metrics.append(tf.keras.metrics.MeanSquaredError(name="mse"))
        else:
            metrics.append(str(name))
    return metrics


def build_lstm_attention(
    input_shape: tuple[int, int],
    config: dict[str, Any] | None = None,
) -> tf.keras.Model:
    """Build and compile the paper's LSTM-AM (BiLSTM + Attention) regression model.

    Parameters
    ----------
    input_shape:
        Sequence shape ``(lookback, n_features)``, matching ``build_sequences``.
    config:
        Optional configuration dictionary overriding ``configs/models.yaml``.
    """
    lookback, n_features = _validate_input_shape(input_shape)
    cfg = _resolve_lstm_am_config(config)

    bilstm_1_units = int(cfg["bilstm_1_units"])
    attention_type = str(cfg["attention_type"]).lower()
    projection_units = int(cfg["projection_units"])
    bilstm_2_units = int(cfg["bilstm_2_units"])
    dropout_rate = float(cfg["dropout_rate"])
    output_units = int(cfg["output_units"])
    output_l2_reg = float(cfg["output_l2_reg"])
    learning_rate = float(cfg["learning_rate"])
    loss = str(cfg["loss"])
    metrics = _build_metrics(cfg.get("metrics", ["mae", "rmse"]))

    if attention_type not in ("dot", "additive"):
        raise ValueError(
            f"Unsupported attention_type={attention_type!r}; expected 'dot' or 'additive'."
        )
    if projection_units <= 0:
        raise ValueError(
            f"projection_units must be positive, got {projection_units}."
        )

    regularizer = (
        tf.keras.regularizers.L2(output_l2_reg) if output_l2_reg > 0.0 else None
    )

    inputs = tf.keras.Input(shape=(lookback, n_features), name="sequence_input")

    # Step 1: 64-unit BiLSTM -> (batch, lookback, 128)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(bilstm_1_units, return_sequences=True),
        name="bilstm_1",
    )(inputs)

    # Step 2: Self-attention over the BiLSTM sequence -> (batch, lookback, 128)
    if attention_type == "dot":
        x = tf.keras.layers.Attention(name="attention")([x, x])
    else:
        x = tf.keras.layers.AdditiveAttention(name="attention")([x, x])

    # Step 3: Per-timestep linear Dense projection -> (batch, lookback, 64)
    # Applied independently to each timestep to preserve the 24-hour sequence length
    # as an explicit implementation assumption for the paper's ambiguous "Reshape to 64".
    x = tf.keras.layers.Dense(units=projection_units, name="project_to_64")(x)

    # Step 4: 32-unit BiLSTM -> (batch, 64)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(bilstm_2_units, return_sequences=False),
        name="bilstm_2",
    )(x)

    # Step 5: Dropout -> (batch, 64)
    x = tf.keras.layers.Dropout(rate=dropout_rate, name="dropout")(x)

    # Step 6: Scalar PM2.5 output -> (batch, 1)
    outputs = tf.keras.layers.Dense(
        units=output_units,
        kernel_regularizer=regularizer,
        name="pm25_output",
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="lstm_am_pm25")
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
    return model
