"""Loss functions for MLP training."""

from __future__ import annotations

import numpy as np


class MeanSquaredError:
    """Mean Squared Error utility for educational MLP experiments.

    Purpose:
        Compute scalar MSE between targets and predictions.
    """

    @staticmethod
    def loss(y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """Compute mean squared error.

        Parameters:
            y_pred (np.ndarray): Predicted outputs shape ``(n_samples, output_dim)``.
            y_true (np.ndarray): Target outputs same shape as ``y_pred``.

        Returns:
            float: ``mean((y_true - y_pred)^2)``.
        """
        err = y_true - y_pred
        return float(np.mean(err ** 2))
