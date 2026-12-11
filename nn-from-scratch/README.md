# nn-from-scratch: backpropagation by hand, in NumPy

![CI](https://github.com/Dongjeen/nn-from-scratch/actions/workflows/ci.yml/badge.svg)

A small neural-network library written with **NumPy only**: linear layers, ReLU and sigmoid, softmax cross-entropy, SGD with momentum, and Adam. Every gradient is derived and coded by hand, with no automatic differentiation. Then it is **proved correct** two independent ways.

I wrote it after the neural-network fundamentals course at Microsoft AI School. Frameworks hide backpropagation behind `loss.backward()`, and I wanted to be able to explain every line of it.

[한국어 README](README.ko.md)

## Results

| | |
|---|---|
| Handwritten digits (8×8, scikit-learn), 64 → 128 → 64 → 10 | **96.9%** test accuracy, trained in under a second on a CPU |
| Backprop vs numerical derivatives (40 random networks) | worst relative error **2.7 × 10⁻⁹** |
| Backprop vs JAX automatic differentiation | largest difference **5.6 × 10⁻¹⁷**, the limit of float64 |

![Learning curves](figures/01_learning_curves.png)

Training accuracy reaches 100% while validation stays near 96%. The network memorises the 1,078 training digits, and that gap is the overfitting a real project would fight with more data, regularisation or early stopping.

## How it works

Every layer has the same two methods:

```python
out = layer.forward(x)  # compute, and remember what backward will need
dx = layer.backward(dout)  # dout = dLoss/d(out)  ->  returns dLoss/dx, stores dLoss/dW
```

`Sequential.backward` simply calls them in reverse order. **That loop is the chain rule.**

| Layer | Forward | Backward (hand-derived) |
|---|---|---|
| `Linear` | `y = x @ W + b` | `dW = x.T @ dout`, `db = dout.sum(0)`, `dx = dout @ W.T` |
| `ReLU` | `max(0, x)` | `dout * (x > 0)` |
| `Sigmoid` | `1 / (1 + e^-x)` | `dout * y * (1 - y)` (at most 0.25: see below) |
| `SoftmaxCrossEntropy` | `-mean(log softmax(z)[y])` | `(softmax(z) - onehot(y)) / N` |

Two numerical details matter in practice. Softmax subtracts each row's maximum before `exp`, so logits like 1000 don't overflow to `inf`. Sigmoid uses two branches for the same reason. Both are tested.

## How I know the gradients are right

1. **Numerical gradient check** ([`gradcheck.py`](src/tinynet/gradcheck.py)). Nudge every single weight by ±10⁻⁵, re-run the network, and compare `(L(w+h) − L(w−h)) / 2h` with the backprop value. Checked for ReLU and sigmoid networks, and for the gradient with respect to the input.
2. **The check is shown to catch bugs.** A test plants a realistic mistake (dividing `dW` by the batch size twice) and asserts that the check fails. A check that never fails proves nothing.
3. **JAX as an independent reference.** The same network is written as a plain function and differentiated by JAX's autodiff. The loss and every gradient must match to 10⁻¹².

One thing I got wrong on the way: my first error measure took the *worst single element*, and it failed now and then on correct code. Where a true gradient is almost exactly 0, the finite-difference rounding noise is large relative to it. The standard measure (`‖a − b‖ / (‖a‖ + ‖b‖)`, as in Stanford CS231n) fixed it and left a 40× margin.

Other tests cover optimizer arithmetic (momentum, Adam's bias correction), overflow-safe softmax and sigmoid, weight-initialisation scales, scaling the data with **training-set statistics only** (no test-set leakage), the classic "can it memorise 20 examples?" sanity check, and >95% accuracy end to end. **17 tests**, run on Ubuntu and Windows in CI.

## Experiments

### Why initialisation matters: vanishing gradients

![Vanishing gradients](figures/03_vanishing_gradients.png)

The test: 6 hidden layers, gradient size at each layer before any training.

- **Sigmoid with small random weights (0.01):** the gradient shrinks from 0.2 at the last layer to **9 × 10⁻¹¹** at the first. Each sigmoid multiplies it by at most 0.25 on the way back, and tiny weights shrink it further. The network stays at **10% accuracy, which is guessing**.
- **Sigmoid with Xavier init:** much better (2 × 10⁻⁴ at the first layer), but it still only reaches 37% in 15 epochs.
- **ReLU with He init:** the gradient stays about the same size through every layer, and the net reaches **95%**. This is why ReLU + He init became the default.

### Optimizers: momentum changes the effective step size

![Optimizers](figures/02_optimizers.png)

My first version of this chart compared SGD and momentum at the same learning rate. Momentum dropped fastest, then **stalled at a worse loss (0.29 vs 0.18)**. The reason: momentum 0.9 accumulates past steps, so each step is about 1 / (1 − 0.9) = **10× bigger**. With the learning rate cut 10× to match, momentum lands where plain SGD does (0.185). Adam ends lowest (0.156). So "momentum is faster" only holds when the learning rate is adjusted along with it.

### What it gets wrong

![Mistakes](figures/04_mistakes.png)

11 of 360 test digits are wrong. Most mistakes involve 4s, and the most common is **4 read as 8** (twice). At 8×8 pixels, several of these are hard for a person to read too.

## Run it

```bash
git clone https://github.com/Dongjeen/nn-from-scratch.git
cd nn-from-scratch
pip install -e ".[dev]"
pytest -q                          # gradient checks, JAX comparison, training
python -m tinynet.experiments      # re-creates every figure and figures/results.json
```

```python
from tinynet import mlp, Adam
from tinynet.train import load_digits, fit, evaluate

data = load_digits()
model = mlp([64, 128, 64, 10])
fit(model, Adam(model, 1e-3), data, epochs=40)
print(evaluate(model, data.x_test, data.y_test))  # (loss, accuracy)
```

## Project layout

```
src/tinynet/
  layers.py       Linear, ReLU, Sigmoid with hand-written backward passes
  losses.py       softmax + cross-entropy and its simple combined gradient
  model.py        Sequential (forward in order, backward in reverse) and an mlp() helper
  optim.py        SGD with momentum, Adam with bias correction
  gradcheck.py    numerical gradients and the comparison
  train.py        digits data (train-only scaling), mini-batch training loop
  experiments.py  every figure in this README
```

## Tools

Python · NumPy · scikit-learn (dataset only) · matplotlib · JAX (tests only) · pytest · GitHub Actions
