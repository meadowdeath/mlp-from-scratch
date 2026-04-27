# MLP Mathematical Breakdown

## 1) Architecture

This implementation uses a 3-3-1 network:

- Input: `x in R^3`
- Hidden: 3 sigmoid neurons
- Output: 1 sigmoid neuron

Equations for a batch `X`:

1. `Z1 = XW1 + b1`
2. `A1 = sigmoid(Z1)`
3. `Z2 = A1W2 + b2`
4. `A2 = sigmoid(Z2)`

`A2` is the predicted probability.

## 2) Loss function

MSE is used (same spirit as your original code):

- `L = mean((Y - A2)^2)`

## 3) Backpropagation (MSE + sigmoid)

Let `N` be sample count.

1. `dA2 = (2/N) * (A2 - Y)`
2. `dZ2 = dA2 * A2*(1-A2)`
3. `dW2 = A1^T dZ2`
4. `db2 = sum_rows(dZ2)`
5. `dA1 = dZ2 W2^T`
6. `dZ1 = dA1 * A1*(1-A1)`
7. `dW1 = X^T dZ1`
8. `db1 = sum_rows(dZ1)`

## 4) Parameter updates (SGD)

For learning rate `eta`:

- `W1 <- W1 - eta * dW1`
- `b1 <- b1 - eta * db1`
- `W2 <- W2 - eta * dW2`
- `b2 <- b2 - eta * db2`

## 5) Classification decision

- Predicted class = `1` if probability `>= 0.5`, else `0`.

## 6) Common mistakes

- Not normalizing inputs, causing unstable sigmoid saturation.
- Shape mismatch between labels `(n,1)` and predictions.
- Confusing probability output with thresholded class output.
- Using too large learning rate leading to oscillation/divergence.
