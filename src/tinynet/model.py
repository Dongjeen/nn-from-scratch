"""A stack of layers: forward runs them in order, backward runs them in reverse."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .layers import Layer, Linear, ReLU, Sigmoid


class Sequential:
    def __init__(self, *layers: Layer):
        self.layers = list(layers)

    def forward(self, x: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, dout: np.ndarray) -> np.ndarray:
        # The chain rule, applied layer by layer from the loss back to the input.
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return dout

    def parameters(self) -> Iterator[tuple[str, Layer, str]]:
        """(unique name, layer, key) for every trainable array, e.g. ("0.W", layer, "W")."""
        for i, layer in enumerate(self.layers):
            for key in layer.params:
                yield f"{i}.{key}", layer, key

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x).argmax(axis=1)

    def __repr__(self) -> str:
        return "Sequential(" + ", ".join(map(repr, self.layers)) + ")"


def mlp(sizes: list[int], activation: str = "relu", init: str | None = None, seed: int = 0) -> Sequential:
    """mlp([64, 128, 64, 10]) -> Linear, ReLU, Linear, ReLU, Linear (logits; softmax is in the loss)."""
    rng = np.random.default_rng(seed)
    act = {"relu": ReLU, "sigmoid": Sigmoid}[activation]
    init = init or ("he" if activation == "relu" else "xavier")
    layers: list[Layer] = []
    for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
        layers.append(Linear(n_in, n_out, init=init, rng=rng))
        if i < len(sizes) - 2:
            layers.append(act())
    return Sequential(*layers)
