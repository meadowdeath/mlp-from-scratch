"""Stochastic gradient descent optimizer for parameter dictionaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class SgdConfig:
    """Configuration for SGD updates.

    Attributes:
        lr (float): Learning rate; must be > 0.
    """

    lr: float = 0.1


class SgdOptimizer:
    """Apply in-place SGD updates to model parameters."""

    def __init__(self, config: SgdConfig) -> None:
        if config.lr <= 0:
            raise ValueError("lr must be > 0")
        self.cfg = config

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> None:
        """Update parameters with SGD: ``param <- param - lr * grad``.

        Parameters:
            params (Dict[str, np.ndarray]): Mutable parameter arrays.
            grads (Dict[str, np.ndarray]): Gradients matching params keys/shapes.

        Raised exceptions:
            KeyError: If a gradient for a parameter is missing.
            ValueError: If a gradient shape mismatches parameter shape.

        Side effects:
            Mutates ``params`` arrays in place.
        """
        for key, param in params.items():
            if key not in grads:
                raise KeyError(f"missing gradient for '{key}'")
            if grads[key].shape != param.shape:
                raise ValueError(
                    f"gradient shape mismatch for '{key}': expected {param.shape}, got {grads[key].shape}"
                )
            param -= self.cfg.lr * grads[key]
