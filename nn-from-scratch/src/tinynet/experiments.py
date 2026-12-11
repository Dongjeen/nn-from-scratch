"""Reproduce every figure in the README:  python -m tinynet.experiments"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .losses import SoftmaxCrossEntropy  # noqa: E402
from .model import mlp  # noqa: E402
from .optim import SGD, Adam  # noqa: E402
from .train import evaluate, fit, load_digits  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "figures"
BLUE, ORANGE, GREEN, GREY, TEXT = "#257de0", "#f47230", "#00a37a", "#9a9a9a", "#191919"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "legend.frameon": False,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def learning_curves(data, results: dict) -> None:
    model = mlp([64, 128, 64, 10], seed=0)
    h = fit(model, Adam(model, 1e-3), data, epochs=40)
    _, test_acc = evaluate(model, data.x_test, data.y_test)
    results["main_model"] = {
        "layers": repr(model),
        "test_accuracy": round(test_acc, 4),
        "final_train_acc": round(h.train_acc[-1], 4),
        "final_val_acc": round(h.val_acc[-1], 4),
    }

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
    epochs = range(1, len(h.train_loss) + 1)
    for ax, tr, va, label in ((a, h.train_loss, h.val_loss, "Loss"), (b, h.train_acc, h.val_acc, "Accuracy")):
        ax.plot(epochs, tr, color=BLUE, lw=2)
        ax.plot(epochs, va, color=ORANGE, lw=2)
        ax.annotate("train", (epochs[-1], tr[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=TEXT)
        ax.annotate(
            "validation", (epochs[-1], va[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=TEXT
        )
        ax.set_xlabel("Epoch")
        ax.set_title(label)
    b.set_ylim(0.8, 1.005)
    fig.suptitle(
        f"64 → 128 → 64 → 10, Adam: {test_acc:.1%} on the held-out test set", x=0.01, ha="left", fontweight="bold"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=6)  # room for the title and the end-of-line labels
    fig.savefig(OUT / "01_learning_curves.png", facecolor="white")
    plt.close(fig)
    return model


def optimizers(data, results: dict, seeds=(0, 1, 2)) -> None:
    # (name, optimizer factory, colour, line style). Same hue for the two momentum runs.
    configs = [
        ("SGD, lr 0.05", lambda m: SGD(m, 0.05), GREY, "-"),
        ("SGD + momentum 0.9, lr 0.05", lambda m: SGD(m, 0.05, 0.9), BLUE, "--"),
        ("SGD + momentum 0.9, lr 0.005", lambda m: SGD(m, 0.005, 0.9), BLUE, "-"),
        ("Adam, lr 0.001", lambda m: Adam(m, 1e-3), ORANGE, "-"),
    ]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    results["optimizers"] = {}
    for name, make, color, style in configs:
        curves = []
        for s in seeds:
            m = mlp([64, 128, 64, 10], seed=s)
            curves.append(fit(m, make(m), data, epochs=25, seed=s).val_loss)
        mean = np.mean(curves, axis=0)
        ax.plot(range(1, len(mean) + 1), mean, color=color, ls=style, lw=2, label=name)
        results["optimizers"][name] = {
            "val_loss_epoch1": round(float(mean[0]), 3),
            "val_loss_epoch5": round(float(mean[4]), 3),
            "best_val_loss": round(float(mean.min()), 3),
        }
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation loss (log scale)")
    ax.set_title("Momentum 0.9 makes each step ~10× bigger: at the same lr it stalls early")
    ax.legend(fontsize=9)
    fig.text(
        0,
        -0.04,
        f"Mean of {len(seeds)} seeds. With lr cut 10×, momentum matches plain SGD; Adam ends lowest.",
        color=GREY,
        fontsize=9,
    )
    fig.savefig(OUT / "02_optimizers.png", facecolor="white")
    plt.close(fig)


def vanishing_gradients(data, results: dict) -> None:
    """Gradient size at each layer of a 6-hidden-layer net, before any training."""
    setups = {
        "Sigmoid + small random init (0.01)": ("sigmoid", "small", GREY),
        "Sigmoid + Xavier init": ("sigmoid", "xavier", BLUE),
        "ReLU + He init": ("relu", "he", ORANGE),
    }
    sizes = [64] + [64] * 6 + [10]
    loss = SoftmaxCrossEntropy()
    x, y = data.x_train[:256], data.y_train[:256]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
    results["vanishing_gradients"] = {}
    for name, (act, init, color) in setups.items():
        m = mlp(sizes, act, init, seed=0)
        loss.forward(m.forward(x), y)
        m.backward(loss.backward())
        norms = [float(np.linalg.norm(layer.grads["W"])) for _, layer, key in m.parameters() if key == "W"]
        a.plot(range(1, len(norms) + 1), norms, marker="o", color=color, lw=2, label=name)
        h = fit(m, Adam(m, 1e-3), data, epochs=15)
        b.plot(range(1, 16), h.val_acc, color=color, lw=2, label=name)
        results["vanishing_gradients"][name] = {
            "grad_norm_first_layer": f"{norms[0]:.1e}",
            "grad_norm_last_layer": f"{norms[-1]:.1e}",
            "val_acc_after_15_epochs": round(h.val_acc[-1], 3),
        }
    a.set_yscale("log")
    a.set_xlabel("Layer (1 = nearest the input)")
    a.set_ylabel("Gradient norm of W (log scale)")
    a.set_title("Gradient size at initialization")
    a.legend(fontsize=9, loc="lower right")
    b.set_xlabel("Epoch")
    b.set_ylabel("Validation accuracy")
    b.set_title("Same nets (6 hidden layers), trained with Adam")
    fig.suptitle(
        "Small random weights + sigmoid: the gradient almost vanishes before it reaches the first layer",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(OUT / "03_vanishing_gradients.png", facecolor="white")
    plt.close(fig)


def mistakes(model, data, results: dict) -> None:
    pred = model.predict(data.x_test)
    cm = np.zeros((10, 10), int)
    for t, p in zip(data.y_test, pred, strict=True):
        cm[t, p] += 1
    off = [(cm[i, j], i, j) for i in range(10) for j in range(10) if i != j and cm[i, j]]
    results["most_confused"] = [f"{i} read as {j}: {n}" for n, i, j in sorted(off, reverse=True)[:3]]

    wrong = np.flatnonzero(pred != data.y_test)
    fig = plt.figure(figsize=(12, 4.2))
    ax = fig.add_axes([0.0, 0.0, 0.36, 0.9])
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test set)")
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(
                    j,
                    i,
                    cm[i, j],
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else TEXT,
                )
    for k, idx in enumerate(wrong[:12]):
        sub = fig.add_axes([0.42 + (k % 6) * 0.095, 0.47 - (k // 6) * 0.47, 0.085, 0.36])
        sub.imshow(data.images_test[idx], cmap="gray_r")
        sub.set_xticks([])
        sub.set_yticks([])
        sub.set_frame_on(False)
        sub.set_title(f"true {data.y_test[idx]} → {pred[idx]}", fontsize=9, loc="center", fontweight="normal")
    fig.text(
        0.42, 0.93, f"{len(wrong)} of {len(pred)} test digits wrong (8×8 pixels each)", fontweight="bold", fontsize=12
    )
    fig.savefig(OUT / "04_mistakes.png", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    data = load_digits()
    results: dict = {}
    model = learning_curves(data, results)
    optimizers(data, results)
    vanishing_gradients(data, results)
    mistakes(model, data, results)
    (OUT / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
