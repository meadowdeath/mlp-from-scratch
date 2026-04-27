"""Executable MLP example based on the original class dataset."""

from __future__ import annotations

import numpy as np

from core.models import MlpModel
from engine.trainer import Trainer
from optim.sgd_optimizer import SgdConfig, SgdOptimizer
from viz.visualizer import Visualizer


def main() -> None:
    """Train and evaluate a 3-3-1 MLP for a small binary dataset.

    Purpose:
        Replicate the original exercise with clean architecture and full docs.
    """
    x = np.array(
        [
            [2, 60, 50],
            [1, 70, 65],
            [6, 80, 70],
            [8, 90, 85],
        ],
        dtype=float,
    ) / 100.0
    y = np.array([[0], [0], [1], [1]], dtype=float)

    model = MlpModel(input_dim=3, hidden_units=3, output_dim=1, seed=1)
    optimizer = SgdOptimizer(SgdConfig(lr=0.1))
    trainer = Trainer(model, optimizer)

    history = trainer.fit(x, y, epochs=2000)
    y_hat = trainer.predict_proba(x)

    test = np.array([[8, 85, 60]], dtype=float) / 100.0
    y_test = trainer.predict_proba(test)
    print("New sample prediction (probability):", y_test)
    print("New sample prediction (class):", int(trainer.predict_class(test)[0, 0]))

    Visualizer.plot_training_curves(history["mse"], history["accuracy"])
    Visualizer.plot_real_vs_prediction(y, y_hat)


if __name__ == "__main__":
    main()
