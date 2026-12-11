"""Optimizers: how to turn gradients into parameter updates."""

from __future__ import annotations

import numpy as np

from .model import Sequential


class SGD:
    """w -= lr * grad, optionally with momentum.

    Momentum keeps a running velocity, like a ball rolling downhill: it speeds up along
    consistent directions and damps the zig-zag across a narrow valley.
    """

    def __init__(self, model: Sequential, lr: float = 0.1, momentum: float = 0.0):
        self.model, self.lr, self.momentum = model, lr, momentum
        self.velocity = {name: np.zeros_like(layer.params[key]) for name, layer, key in model.parameters()}

    def step(self) -> None:
        for name, layer, key in self.model.parameters():
            v = self.velocity[name]
            v *= self.momentum
            v -= self.lr * layer.grads[key]
            layer.params[key] += v


class Adam:
    """Momentum plus a per-parameter step size from the running average of squared gradients.

    m: average gradient (direction), v: average squared gradient (scale).
    Both start at zero, so early averages are too small; dividing by (1 - beta^t)
    ("bias correction") fixes that. Without it, the first steps would be tiny.
    """

    def __init__(
        self, model: Sequential, lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8
    ):
        self.model, self.lr, self.beta1, self.beta2, self.eps = model, lr, beta1, beta2, eps
        self.m = {name: np.zeros_like(layer.params[key]) for name, layer, key in model.parameters()}
        self.v = {name: np.zeros_like(layer.params[key]) for name, layer, key in model.parameters()}
        self.t = 0

    def step(self) -> None:
        self.t += 1
        for name, layer, key in self.model.parameters():
            g = layer.grads[key]
            self.m[name] = self.beta1 * self.m[name] + (1 - self.beta1) * g
            self.v[name] = self.beta2 * self.v[name] + (1 - self.beta2) * g * g
            m_hat = self.m[name] / (1 - self.beta1**self.t)
            v_hat = self.v[name] / (1 - self.beta2**self.t)
            layer.params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
