"""Matplotlib visualization helpers for MLP diagnostics."""

from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np


class Visualizer:
    """Centralized plotting helpers for MLP training and predictions."""

    @staticmethod
    def plot_training_curves(mse: Sequence[float], accuracy: Sequence[float]) -> None:
        """Plot MSE and accuracy per epoch.

        Raised exceptions:
            ValueError: If lengths of ``mse`` and ``accuracy`` differ.
        """
        if len(mse) != len(accuracy):
            raise ValueError(f"mse and accuracy length mismatch: {len(mse)} vs {len(accuracy)}")

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].set_title("MLP - MSE")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("MSE")
        axes[0].plot(mse)
        axes[0].grid(True)

        axes[1].set_title("MLP - Accuracy")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].plot(accuracy)
        axes[1].set_ylim(0.0, 1.05)
        axes[1].grid(True)

        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_real_vs_prediction(y_true: np.ndarray, y_pred: np.ndarray) -> None:
        """Plot ground-truth vs predicted values sample-by-sample."""
        y_t = np.asarray(y_true).reshape(-1)
        y_p = np.asarray(y_pred).reshape(-1)
        if y_t.shape[0] != y_p.shape[0]:
            raise ValueError(f"y_true and y_pred length mismatch: {y_t.shape[0]} vs {y_p.shape[0]}")

        plt.figure(figsize=(7, 4))
        plt.plot(y_t, marker="o", linestyle="none", label="Real")
        plt.plot(y_p, marker="x", linestyle="none", label="Prediction")
        plt.title("Real vs Prediction")
        plt.xlabel("Sample")
        plt.ylabel("Value")
        plt.grid(True)
        plt.legend()
        plt.show()
