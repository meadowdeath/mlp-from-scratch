"""MLP training engine with backpropagation."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from core.losses import MeanSquaredError
from core.models import MlpModel
from optim.sgd_optimizer import SgdOptimizer


class Trainer:
    """Coordinate MLP training, backpropagation, and inference.

    Purpose and responsibility:
        Execute the epoch loop, compute gradients via backpropagation, update
        parameters through optimizer, and track training metrics.

    Main attributes:
        model (MlpModel): Neural network model.
        optimizer (SgdOptimizer): Parameter update method.
        history (Dict[str, List[float]]): Per-epoch metrics (`mse`, `accuracy`).

    Behavior/state:
        History accumulates across multiple fit calls unless manually cleared.
    """

    def __init__(self, model: MlpModel, optimizer: SgdOptimizer) -> None:
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = MeanSquaredError()
        self.history: Dict[str, List[float]] = {"mse": [], "accuracy": []}

    def fit(self, x: np.ndarray, y: np.ndarray, epochs: int = 2000) -> Dict[str, List[float]]:
        """Train MLP with full-batch backpropagation.

        Parameters:
            x (np.ndarray): Input matrix shape ``(n_samples, input_dim)``.
            y (np.ndarray): Target matrix shape ``(n_samples, output_dim)`` in {0, 1}.
            epochs (int): Number of epochs; must be >= 1.

        Returns:
            Dict[str, List[float]]: History with `mse` and `accuracy`.

        Raised exceptions:
            ValueError: If epochs invalid, shapes mismatch, or y is non-binary.
        """
        if epochs < 1:
            raise ValueError("epochs must be >= 1")

        x2 = np.asarray(x, dtype=float)
        y2 = np.asarray(y, dtype=float)

        if x2.ndim != 2:
            raise ValueError("x must be a 2D array")
        if y2.ndim != 2:
            raise ValueError("y must be a 2D array")
        if x2.shape[0] != y2.shape[0]:
            raise ValueError(
                f"x and y sample mismatch: {x2.shape[0]} vs {y2.shape[0]}"
            )
        if not np.all(np.isin(y2, [0.0, 1.0])):
            raise ValueError("y must contain only binary values {0, 1}")

        n_samples = x2.shape[0]

        for _ in range(epochs):
            cache = self.model.forward(x2)
            y_hat = cache.a2

            mse = self.loss_fn.loss(y_hat, y2)

            # Backprop for MSE + sigmoid output.
            dA2 = (2.0 / n_samples) * (y_hat - y2)
            dZ2 = dA2 * self.model.sigmoid_derivative_from_activation(y_hat)
            dW2 = cache.a1.T @ dZ2
            db2 = np.sum(dZ2, axis=0, keepdims=True)

            dA1 = dZ2 @ self.model.W2.T
            dZ1 = dA1 * self.model.sigmoid_derivative_from_activation(cache.a1)
            dW1 = cache.x.T @ dZ1
            db1 = np.sum(dZ1, axis=0, keepdims=True)

            grads = {
                "W1": dW1,
                "b1": db1,
                "W2": dW2,
                "b2": db2,
            }
            self.optimizer.step(self.model.parameters(), grads)

            preds = self.model.predict_class(x2)
            acc = float(np.mean(preds == y2))

            self.history["mse"].append(mse)
            self.history["accuracy"].append(acc)

        return self.history

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Predict probabilities using current model parameters."""
        return self.model.predict_proba(x)

    def predict_class(self, x: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict binary classes using current model parameters."""
        return self.model.predict_class(x, threshold=threshold)
