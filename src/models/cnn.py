"""1D Convolutional Neural Network (CNN) model builder for Member 4.

Implements the paper's CNN architecture (Section 7 of the four-member contract):
    Input(lookback, n_features)
    -> Conv1D(64 filters, kernel_size=5, activation='relu')
    -> MaxPooling1D(pool_size=2)
    -> Dropout(0.3)
    -> Flatten()
    -> Dense(32, activation='relu')
    -> Dense(1)

Training hyperparameters (Adam lr=0.0001, batch_size=64, epochs=200,
early_stopping_patience=10) are configured in ``configs/models.yaml``.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import tensorflow as tf

from src.common.config import get_project_root, load_yaml


DEFAULT_CNN_CONFIG: dict[str, Any] = {
    "conv_filters": 64,
    "kernel_size": 5,
    "conv_activation": "relu",
    "conv_padding": "valid",
    "pool_size": 2,
    "dropout_rate": 0.3,
    "dense_units": 32,
    "dense_activation": "relu",
    "output_units": 1,
    "optimizer": "adam",
    "learning_rate": 0.0001,
    "loss": "mse",
    "metrics": ["mae", "rmse"],
    "batch_size": 64,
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


def _resolve_cnn_config(config: dict[str, Any] | None) -> dict[str, Any]:
    """Merge hardcoded defaults, configs/models.yaml (if present), and caller overrides."""
    merged = deepcopy(DEFAULT_CNN_CONFIG)
    models_yaml = get_project_root() / "configs" / "models.yaml"
    if models_yaml.exists():
        loaded = load_yaml(models_yaml)
        yaml_cnn = loaded.get("models", {}).get("cnn")
        if isinstance(yaml_cnn, dict):
            merged.update(yaml_cnn)

    if isinstance(config, dict):
        if "models" in config and isinstance(config["models"], dict):
            override = config["models"].get("cnn", {})
        elif "cnn" in config and isinstance(config["cnn"], dict):
            override = config["cnn"]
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


def build_cnn(
    input_shape: tuple[int, int],
    config: dict[str, Any] | None = None,
) -> tf.keras.Model:
    """Build and compile the paper's 1D CNN regression model.

    Parameters
    ----------
    input_shape:
        Sequence shape ``(lookback, n_features)``, matching ``build_sequences``.
    config:
        Optional configuration dictionary overriding ``configs/models.yaml``.
    """
    lookback, n_features = _validate_input_shape(input_shape)
    cfg = _resolve_cnn_config(config)

    conv_filters = int(cfg["conv_filters"])
    kernel_size = int(cfg["kernel_size"])
    conv_activation = str(cfg["conv_activation"])
    conv_padding = str(cfg["conv_padding"])
    pool_size = int(cfg["pool_size"])
    dropout_rate = float(cfg["dropout_rate"])
    dense_units = int(cfg["dense_units"])
    dense_activation = str(cfg["dense_activation"])
    output_units = int(cfg["output_units"])
    learning_rate = float(cfg["learning_rate"])
    loss = str(cfg["loss"])
    metrics = _build_metrics(cfg.get("metrics", ["mae", "rmse"]))

    if conv_padding == "valid" and lookback < kernel_size:
        raise ValueError(
            f"lookback ({lookback}) must be >= kernel_size ({kernel_size}) for valid Conv1D."
        )
    conv_out_len = lookback - kernel_size + 1 if conv_padding == "valid" else lookback
    if conv_out_len < pool_size:
        raise ValueError(
            f"Conv1D output length ({conv_out_len}) must be >= pool_size ({pool_size})."
        )

    inputs = tf.keras.Input(shape=(lookback, n_features), name="sequence_input")
    x = tf.keras.layers.Conv1D(
        filters=conv_filters,
        kernel_size=kernel_size,
        activation=conv_activation,
        padding=conv_padding,
        name="conv1d",
    )(inputs)
    x = tf.keras.layers.MaxPooling1D(pool_size=pool_size, name="max_pooling1d")(x)
    x = tf.keras.layers.Dropout(rate=dropout_rate, name="dropout")(x)
    x = tf.keras.layers.Flatten(name="flatten")(x)
    x = tf.keras.layers.Dense(
        units=dense_units,
        activation=dense_activation,
        name="dense_hidden",
    )(x)
    outputs = tf.keras.layers.Dense(units=output_units, name="pm25_output")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="cnn_pm25")
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
    return model
