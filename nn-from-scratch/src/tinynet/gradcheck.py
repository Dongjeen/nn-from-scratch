"""Check hand-written backward passes against numerical derivatives.

Central difference:  df/dw ≈ (f(w + h) - f(w - h)) / 2h
Error is O(h²), so with float64 and h = 1e-5 a correct backward pass agrees to about 1e-9.
A wrong one (a missing transpose, a forgotten 1/N) is off by order 1.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .losses import SoftmaxCrossEntropy
from .model import Sequential


def numerical_gradient(f: Callable[[], float], x: np.ndarray, h: float = 1e-5) -> np.ndarray:
    """Gradient of f() with respect to array x, which f reads. x is changed in place and restored."""
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        original = x[i]
        x[i] = original + h
        plus = f()
        x[i] = original - h
        minus = f()
        x[i] = original
        grad[i] = (plus - minus) / (2 * h)
    return grad


def relative_error(a: np.ndarray, b: np.ndarray) -> float:
    """||a - b|| / (||a|| + ||b||) over the whole array.

    Judging each element separately is too strict: where a true gradient is ~0, the
    finite-difference rounding noise (~1e-11) is large *relative* to it. The norm-based
    measure is the usual one (e.g. Stanford CS231n): < 1e-7 means the backward pass is right.
    """
    return float(np.linalg.norm(a - b) / max(1e-12, np.linalg.norm(a) + np.linalg.norm(b)))


def check_model(model: Sequential, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Relative error between backprop and numerical gradients, for every parameter array."""
    loss = SoftmaxCrossEntropy()

    def f() -> float:
        return loss.forward(model.forward(x), y)

    f()
    model.backward(loss.backward())
    analytic = {name: layer.grads[key].copy() for name, layer, key in model.parameters()}
    return {
        name: relative_error(analytic[name], numerical_gradient(f, layer.params[key]))
        for name, layer, key in model.parameters()
    }
