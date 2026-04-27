# MLP Package

Minimal educational NumPy implementation of a 1-hidden-layer MLP designed to expose the learning dynamics of nonlinear binary classification.

## Quick Start

```bash
python -m pip install -r requirements.txt
python -m examples.main
```

## Description

This project demonstrates the complete MLP workflow:

- model initialization
- full-batch forward and backpropagation passes
- parameter updates with SGD
- visualization of loss/accuracy trends and prediction quality

The code is intentionally modular so model, optimizer, trainer, and plotting logic remain easy to inspect.

## Motivation

This repository is educational. It uses NumPy instead of high-level ML frameworks so each tensor operation is explicit.
The MLP extends linear models by adding a hidden nonlinear transformation, enabling more expressive decision functions.

The project is useful for studying:

- how hidden/output sigmoid activations transform inputs
- how gradients flow backward through layers
- how optimization changes prediction quality over epochs

## MLP Overview

For batch input `X`:

```text
Z1 = XW1 + b1
A1 = sigmoid(Z1)
Z2 = A1W2 + b2
A2 = sigmoid(Z2)
```

`A2` is the predicted probability for class `1`.
Classes are obtained by thresholding probabilities at `0.5`.

## Project Structure

```text
.
|-- docs/
|   `-- math_breakdown.md         # Full mathematical explanation
|-- core/
|   |-- __init__.py
|   |-- models.py                 # MlpModel + forward cache
|   `-- losses.py                 # MSE utility
|-- engine/
|   |-- __init__.py
|   `-- trainer.py                # Backpropagation training loop
|-- examples/
|   `-- main.py                   # End-to-end demo
|-- optim/
|   |-- __init__.py
|   `-- sgd_optimizer.py          # SGD config and updates
|-- viz/
|   |-- __init__.py
|   `-- visualizer.py             # Curves and prediction plots
|-- requirements.txt
|-- .gitignore
|-- .gitattributes
`-- LICENSE
```

## Installation

Install dependencies from the project root:

```bash
python -m pip install -r requirements.txt
```

If you use Conda, activate your environment first and then run the same command:

```bash
conda activate ia_env
python -m pip install -r requirements.txt
```

## Usage

Run the example from the project root:

```bash
python -m examples.main
```

If you prefer an explicit interpreter, use the Python executable from your active environment:

```bash
<path-to-python> -m examples.main
```

The `examples/` module contains runnable demos and is intended to be executed with `-m`.

The example in [`examples/main.py`](examples/main.py) uses a small normalized tabular dataset with 3 input features and binary targets.

It then:

- initializes a `MlpModel(3, 3, 1)`
- trains with `Trainer.fit(...)`
- predicts on training samples and one new test sample
- opens plots for training curves and real-vs-predicted values

The output comparison plot is sample-index based (not a geometric decision boundary). It is useful for quickly checking calibration and classification consistency.

## Example Output / Behavior

A typical output after training is:

```text
New sample prediction (probability): [[...]]
New sample prediction (class): 0 or 1
```

Expected training behavior:

- MSE decreases over epochs
- accuracy rises and stabilizes
- predicted values approach target labels on the training samples

The script also displays two Matplotlib figures:

- MSE and accuracy versus epoch
- real targets vs model predictions by sample index

## Mathematical Details

For full derivations (forward equations, backpropagation, and SGD updates), see [docs/math_breakdown.md](docs/math_breakdown.md).

## Future Work

- add mini-batch and Adam optimizer variants
- add train/validation split and early stopping
- add unit tests for forward/backward computations
- add deeper architectures and alternative activations

## License

This project is licensed under the MIT License. See [`LICENSE`](LICENSE) for details.
