from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR

from ann_svm_hybrid.config import ExperimentConfig


def _apply_hidden_activation(values: np.ndarray, activation: str) -> np.ndarray:
    if activation == "relu":
        return np.maximum(values, 0.0)
    if activation == "tanh":
        return np.tanh(values)
    if activation == "logistic":
        return 1.0 / (1.0 + np.exp(-values))
    if activation == "identity":
        return values
    raise ValueError(f"Unsupported hidden activation: {activation}")


@dataclass(slots=True)
class ANNTrainingHistory:
    loss_curve: list[float]
    iterations: int
    final_loss: float


class ANNFeatureRegressor:
    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.model = MLPRegressor(
            hidden_layer_sizes=config.hidden_layers,
            activation=config.ann_activation,
            solver="adam",
            alpha=config.ann_alpha,
            batch_size=config.batch_size,
            learning_rate_init=config.learning_rate,
            max_iter=config.epochs,
            shuffle=False,
            random_state=config.random_seed,
            tol=1e-6,
        )
        self.history = ANNTrainingHistory([], 0, float("nan"))

    def fit(self, X: np.ndarray, y: np.ndarray) -> ANNFeatureRegressor:
        self.model.fit(X, y.ravel())
        loss_curve = [float(loss_value) for loss_value in self.model.loss_curve_]
        self.history = ANNTrainingHistory(
            loss_curve=loss_curve,
            iterations=int(self.model.n_iter_),
            final_loss=float(loss_curve[-1]) if loss_curve else float("nan"),
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X).reshape(-1, 1)

    def transform_hidden(self, X: np.ndarray) -> np.ndarray:
        activations = np.asarray(X, dtype=float)
        for layer_index in range(len(self.model.coefs_) - 1):
            linear_response = activations @ self.model.coefs_[layer_index] + self.model.intercepts_[layer_index]
            activations = _apply_hidden_activation(linear_response, self.model.activation)
        return activations


class HybridANNSVMRegressor:
    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.ann = ANNFeatureRegressor(config)
        self.svr = build_svr(config)

    def fit(self, X: np.ndarray, y: np.ndarray) -> HybridANNSVMRegressor:
        self.ann.fit(X, y)
        hybrid_features = self._build_hybrid_features(X)
        self.svr.fit(hybrid_features, y.ravel())
        return self

    def _build_hybrid_features(self, X: np.ndarray) -> np.ndarray:
        hidden_features = self.ann.transform_hidden(X)
        return np.hstack([X, hidden_features])

    def predict(self, X: np.ndarray) -> np.ndarray:
        hybrid_features = self._build_hybrid_features(X)
        return self.svr.predict(hybrid_features).reshape(-1, 1)

    def predict_ann(self, X: np.ndarray) -> np.ndarray:
        return self.ann.predict(X)


def build_svr(config: ExperimentConfig) -> SVR:
    return SVR(
        kernel=config.svr_kernel,
        C=config.svr_c,
        epsilon=config.svr_epsilon,
        gamma=config.svr_gamma,
    )
