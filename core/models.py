"""MLP model definitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class ForwardCache:
    """Intermediate values from an MLP forward pass.

    Attributes:
        x (np.ndarray): Input matrix, shape ``(n_samples, input_dim)``.
        z1 (np.ndarray): Hidden pre-activation, shape ``(n_samples, hidden_units)``.
        a1 (np.ndarray): Hidden activation, same shape as ``z1``.
        z2 (np.ndarray): Output pre-activation, shape ``(n_samples, output_dim)``.
        a2 (np.ndarray): Output activation, same shape as ``z2``.
    """

    x: np.ndarray
    z1: np.ndarray
    a1: np.ndarray
    z2: np.ndarray
    a2: np.ndarray


class MlpModel:
    """Single-hidden-layer MLP with sigmoid activations.

    Purpose and responsibility:
        Hold network parameters and perform forward inference for binary
        classification tasks.

    Main attributes:
        W1 (np.ndarray): Hidden-layer weights, shape ``(input_dim, hidden_units)``.
        b1 (np.ndarray): Hidden-layer bias, shape ``(1, hidden_units)``.
        W2 (np.ndarray): Output-layer weights, shape ``(hidden_units, output_dim)``.
        b2 (np.ndarray): Output-layer bias, shape ``(1, output_dim)``.

    Constructor parameters:
        input_dim (int): Number of input features (>= 1).
        hidden_units (int): Number of hidden neurons (>= 1).
        output_dim (int): Number of outputs; default is 1 for binary tasks.
        seed (int): RNG seed for reproducible initialization.

    Behavior/state:
        Parameters are mutable and expected to be updated by an optimizer.

    Usage example:
        >>> model = MlpModel(input_dim=3, hidden_units=3, output_dim=1, seed=1)
        >>> probs = model.predict_proba(np.array([[0.2, 0.7, 0.6]]))
    """

    def __init__(
        self,
        input_dim: int,
        hidden_units: int = 3,
        output_dim: int = 1,
        seed: int = 1,
    ) -> None:
        if input_dim < 1:
            raise ValueError("input_dim must be >= 1")
        if hidden_units < 1:
            raise ValueError("hidden_units must be >= 1")
        if output_dim < 1:
            raise ValueError("output_dim must be >= 1")

        rng = np.random.default_rng(seed)
        # Xavier-like small initialization for stable sigmoid behavior.
        self.W1 = rng.normal(0.0, 1.0 / np.sqrt(input_dim), size=(input_dim, hidden_units))
        self.b1 = np.zeros((1, hidden_units), dtype=float)
        self.W2 = rng.normal(0.0, 1.0 / np.sqrt(hidden_units), size=(hidden_units, output_dim))
        self.b2 = np.zeros((1, output_dim), dtype=float)

    @staticmethod
    def sigmoid(z: np.ndarray) -> np.ndarray:
        """Compute sigmoid activation ``1/(1+exp(-z))``."""
        return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def sigmoid_derivative_from_activation(a: np.ndarray) -> np.ndarray:
        """Compute sigmoid derivative using activation value: ``a*(1-a)``."""
        return a * (1.0 - a)

    def forward(self, x: np.ndarray) -> ForwardCache:
        """Run full forward pass.

        Parameters:
            x (np.ndarray): Input matrix shape ``(n_samples, input_dim)``.

        Returns:
            ForwardCache: All intermediate tensors used by backprop.

        Raised exceptions:
            ValueError: If ``x`` feature dimension is incompatible.
        """
        x2 = np.atleast_2d(x)
        if x2.shape[1] != self.W1.shape[0]:
            raise ValueError(
                f"feature mismatch: expected {self.W1.shape[0]}, got {x2.shape[1]}"
            )

        z1 = x2 @ self.W1 + self.b1
        a1 = self.sigmoid(z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = self.sigmoid(z2)
        return ForwardCache(x=x2, z1=z1, a1=a1, z2=z2, a2=a2)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Predict output probabilities in [0, 1]."""
        return self.forward(x).a2

    def predict_class(self, x: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict binary classes in {0, 1} from probabilities.

        Parameters:
            x (np.ndarray): Input matrix.
            threshold (float): Decision threshold in [0, 1].

        Returns:
            np.ndarray: Predicted labels shape ``(n_samples, output_dim)``.
        """
        probs = self.predict_proba(x)
        return (probs >= threshold).astype(int)

    def parameters(self) -> Dict[str, np.ndarray]:
        """Return trainable parameter references."""
        return {
            "W1": self.W1,
            "b1": self.b1,
            "W2": self.W2,
            "b2": self.b2,
        }
