"""Layers with hand-written forward and backward passes.

Every layer follows the same contract:

    out  = layer.forward(x)      # remembers what backward will need
    dx   = layer.backward(dout)  # dout = dLoss/d(out); returns dLoss/dx and fills layer.grads

Shapes: x is (batch, features). Nothing here uses automatic differentiation:
the backward methods are the chain rule written out by hand.
"""

from __future__ import annotations

import numpy as np


class Layer:
    def __init__(self) -> None:
        self.params: dict[str, np.ndarray] = {}
        self.grads: dict[str, np.ndarray] = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def backward(self, dout: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def __repr__(self) -> str:
        return type(self).__name__


class Linear(Layer):
    """y = x @ W + b

    Backward (chain rule, with dout = dL/dy):
        dL/dW = x.T @ dout      each weight W[i, j] scales x[:, i] into y[:, j]
        dL/db = sum(dout, axis=0)   the bias is added to every row of the batch
        dL/dx = dout @ W.T      sent back to the previous layer
    """

    def __init__(self, n_in: int, n_out: int, init: str = "he", rng: np.random.Generator | None = None):
        super().__init__()
        rng = rng or np.random.default_rng()
        if init == "he":  # for ReLU: keeps activation variance roughly constant layer to layer
            scale = np.sqrt(2.0 / n_in)
        elif init == "xavier":  # for sigmoid / tanh
            scale = np.sqrt(1.0 / n_in)
        elif init == "small":  # the naive choice; shown in the experiments to fail in deep nets
            scale = 0.01
        else:
            raise ValueError(f"unknown init {init!r}")
        self.params["W"] = rng.normal(0.0, scale, size=(n_in, n_out))
        self.params["b"] = np.zeros(n_out)
        self.init = init

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, dout: np.ndarray) -> np.ndarray:
        self.grads["W"] = self.x.T @ dout
        self.grads["b"] = dout.sum(axis=0)
        return dout @ self.params["W"].T

    def __repr__(self) -> str:
        n_in, n_out = self.params["W"].shape
        return f"Linear({n_in}->{n_out}, init={self.init})"


class ReLU(Layer):
    """y = max(0, x). The gradient passes through where x > 0 and is blocked elsewhere."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.mask = x > 0
        return x * self.mask

    def backward(self, dout: np.ndarray) -> np.ndarray:
        return dout * self.mask


class Sigmoid(Layer):
    """y = 1 / (1 + e^-x),  dy/dx = y (1 - y), which is at most 0.25.

    That 0.25 cap is why deep sigmoid networks learn slowly: each layer multiplies
    the gradient by at most a quarter on the way back (see the experiments).
    """

    def forward(self, x: np.ndarray) -> np.ndarray:
        # Two branches so that np.exp never overflows for large |x|.
        out = np.empty_like(x, dtype=float)
        pos = x >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
        ex = np.exp(x[~pos])
        out[~pos] = ex / (1.0 + ex)
        self.out = out
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        return dout * self.out * (1.0 - self.out)
