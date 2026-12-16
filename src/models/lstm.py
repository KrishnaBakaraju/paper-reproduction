"""Stacked Bidirectional LSTM (paper-labeled 'LSTM') model builder for Member 4.

Implements the paper's stacked BiLSTM architecture (Section 7 of the contract):
    Input(lookback, n_features)
    -> Bidirectional(LSTM(64, return_sequences=True))
    -> Dropout(0.3)
    -> Bidirectional(LSTM(32, return_sequences=False))
    -> Dropout(0.3)
    -> Dense(1, kernel_regularizer=L2(0.01))

Training hyperparameters (Adam lr=0.001, batch_size=16, epochs=200,
early_stopping_patience=10) are configured in ``configs/models.yaml``.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import tensorflow as tf

from src.common.config import get_project_root, load_yaml


DEFAULT_LSTM_CONFIG: dict[str, Any] = {
    "bilstm_1_units": 64,
    "dropout_1_rate": 0.3,
    "bilstm_2_units": 32,
    "dropout_2_rate": 0.3,
    "output_units": 1,
    "output_l2_reg": 0.01,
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


def _resolve_lstm_config(config: dict[str, Any] | None) -> dict[str, Any]:
    """Merge hardcoded defaults, configs/models.yaml (if present), and caller overrides."""
    merged = deepcopy(DEFAULT_LSTM_CONFIG)
    models_yaml = get_project_root() / "configs" / "models.yaml"
    if models_yaml.exists():
        loaded = load_yaml(models_yaml)
        yaml_lstm = loaded.get("models", {}).get("lstm")
        if isinstance(yaml_lstm, dict):
            merged.update(yaml_lstm)

    if isinstance(config, dict):
        if "models" in config and isinstance(config["models"], dict):
            override = config["models"].get("lstm", {})
        elif "lstm" in config and isinstance(config["lstm"], dict):
            override = config["lstm"]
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


def build_lstm(
    input_shape: tuple[int, int],
    config: dict[str, Any] | None = None,
) -> tf.keras.Model:
    """Build and compile the paper's stacked Bidirectional LSTM regression model.

    Parameters
    ----------
    input_shape:
        Sequence shape ``(lookback, n_features)``, matching ``build_sequences``.
    config:
        Optional configuration dictionary overriding ``configs/models.yaml``.
    """
    lookback, n_features = _validate_input_shape(input_shape)
    cfg = _resolve_lstm_config(config)

    bilstm_1_units = int(cfg["bilstm_1_units"])
    dropout_1_rate = float(cfg["dropout_1_rate"])
    bilstm_2_units = int(cfg["bilstm_2_units"])
    dropout_2_rate = float(cfg["dropout_2_rate"])
    output_units = int(cfg["output_units"])
    output_l2_reg = float(cfg["output_l2_reg"])
    learning_rate = float(cfg["learning_rate"])
    loss = str(cfg["loss"])
    metrics = _build_metrics(cfg.get("metrics", ["mae", "rmse"]))

    regularizer = (
        tf.keras.regularizers.L2(output_l2_reg) if output_l2_reg > 0.0 else None
    )

    inputs = tf.keras.Input(shape=(lookback, n_features), name="sequence_input")
    # return_sequences=True preserves the temporal axis for the second BiLSTM layer:
    # (batch, lookback, n_features) -> (batch, lookback, 2 * bilstm_1_units)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(bilstm_1_units, return_sequences=True),
        name="bilstm_1",
    )(inputs)
    x = tf.keras.layers.Dropout(rate=dropout_1_rate, name="dropout_1")(x)
    # Second BiLSTM collapses the temporal axis: (batch, lookback, 128) -> (batch, 2 * bilstm_2_units)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(bilstm_2_units, return_sequences=False),
        name="bilstm_2",
    )(x)
    x = tf.keras.layers.Dropout(rate=dropout_2_rate, name="dropout_2")(x)
    outputs = tf.keras.layers.Dense(
        units=output_units,
        kernel_regularizer=regularizer,
        name="pm25_output",
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="bilstm_pm25")
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
    return model
