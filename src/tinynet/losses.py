"""Softmax + cross-entropy, combined into one layer.

Computed separately, the backward pass of softmax is a full Jacobian matrix. Combined with
cross-entropy, it collapses to something very simple:

    p = softmax(z),   L = -mean(log p[correct class])
    dL/dz = (p - onehot(y)) / N

"Predicted probability minus the truth". That simplicity is why the two always come together.
"""

from __future__ import annotations

import numpy as np


def softmax(z: np.ndarray) -> np.ndarray:
    # Subtracting the row maximum changes nothing mathematically (it cancels in the ratio)
    # but keeps np.exp from overflowing when a logit is large, e.g. 1000.
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class SoftmaxCrossEntropy:
    def forward(self, logits: np.ndarray, y: np.ndarray) -> float:
        """logits: (N, classes); y: (N,) integer labels. Returns the mean loss."""
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_sum = np.log(np.exp(shifted).sum(axis=1))
        log_p = shifted[np.arange(len(y)), y] - log_sum  # log-softmax of the correct class, computed stably
        self.p = softmax(logits)
        self.y = y
        return float(-log_p.mean())

    def backward(self) -> np.ndarray:
        n = len(self.y)
        d = self.p.copy()
        d[np.arange(n), self.y] -= 1.0
        return d / n
