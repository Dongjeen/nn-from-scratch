"""Data loading and the training loop."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .losses import SoftmaxCrossEntropy
from .model import Sequential


@dataclass
class Dataset:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    images_test: np.ndarray  # unscaled 8x8 images, for plotting mistakes


def load_digits(seed: int = 0) -> Dataset:
    """scikit-learn's 1,797 handwritten digits (8x8 pixels, 0-16), split 60/20/20, stratified.

    The scaling statistics come from the TRAINING split only. Computing them on all the
    data would leak information about the test set into training.
    """
    from sklearn.datasets import load_digits as sk_digits
    from sklearn.model_selection import train_test_split

    d = sk_digits()
    x, y = d.data.astype(float), d.target
    idx = np.arange(len(y))
    i_train, i_rest = train_test_split(idx, test_size=0.4, stratify=y, random_state=seed)
    i_val, i_test = train_test_split(i_rest, test_size=0.5, stratify=y[i_rest], random_state=seed)

    mean = x[i_train].mean(axis=0)
    std = x[i_train].std(axis=0) + 1e-8  # some border pixels are always 0
    scale = lambda a: (a - mean) / std  # noqa: E731
    return Dataset(
        scale(x[i_train]),
        y[i_train],
        scale(x[i_val]),
        y[i_val],
        scale(x[i_test]),
        y[i_test],
        d.images[i_test],
    )


@dataclass
class History:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)


def evaluate(model: Sequential, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    loss = SoftmaxCrossEntropy()
    logits = model.forward(x)
    return loss.forward(logits, y), float((logits.argmax(axis=1) == y).mean())


def fit(
    model: Sequential,
    optimizer,
    data: Dataset,
    epochs: int = 30,
    batch_size: int = 32,
    seed: int = 0,
) -> History:
    """Mini-batch training: shuffle, then forward -> loss -> backward -> update, batch by batch."""
    rng = np.random.default_rng(seed)
    loss = SoftmaxCrossEntropy()
    history = History()
    n = len(data.y_train)
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            batch = order[start : start + batch_size]
            logits = model.forward(data.x_train[batch])
            loss.forward(logits, data.y_train[batch])
            model.backward(loss.backward())
            optimizer.step()
        for split, (x, y) in {"train": (data.x_train, data.y_train), "val": (data.x_val, data.y_val)}.items():
            ls, acc = evaluate(model, x, y)
            getattr(history, f"{split}_loss").append(ls)
            getattr(history, f"{split}_acc").append(acc)
    return history
