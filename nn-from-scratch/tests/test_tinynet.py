import numpy as np
import pytest

from tinynet import SGD, Adam, Linear, ReLU, Sequential, Sigmoid, SoftmaxCrossEntropy, mlp
from tinynet.gradcheck import check_model, numerical_gradient, relative_error
from tinynet.losses import softmax
from tinynet.train import evaluate, fit, load_digits

TOL = 1e-7  # norm-based relative error; a correct float64 backward pass scores ~1e-9


def batch(n=8, d=6, k=4, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)), rng.integers(0, k, n)


# --- gradient checks: hand-written backward vs numerical derivative ---------------------------------


@pytest.mark.parametrize("activation", ["relu", "sigmoid"])
@pytest.mark.parametrize("seed", range(3))
def test_full_network_gradients_match_numerical(activation, seed):
    x, y = batch(seed=seed)
    model = mlp([6, 7, 5, 4], activation, seed=seed)
    errors = check_model(model, x, y)
    assert max(errors.values()) < TOL, errors


def test_input_gradient_matches_numerical():
    x, y = batch()
    model, loss = mlp([6, 5, 4], seed=1), SoftmaxCrossEntropy()
    loss.forward(model.forward(x), y)
    dx = model.backward(loss.backward())
    numeric = numerical_gradient(lambda: loss.forward(model.forward(x), y), x)
    assert relative_error(dx, numeric) < TOL


def test_gradcheck_catches_a_wrong_backward_pass():
    """Proof that the check has teeth: break Linear.backward on purpose and it must fail."""

    class BrokenLinear(Linear):
        def backward(self, dout):
            dx = super().backward(dout)
            self.grads["W"] = self.grads["W"] / len(dout)  # a plausible bug: dividing by N twice
            return dx

    x, y = batch()
    model = Sequential(
        BrokenLinear(6, 5, rng=np.random.default_rng(0)), ReLU(), Linear(5, 4, rng=np.random.default_rng(1))
    )
    assert check_model(model, x, y)["0.W"] > 0.1


# --- an independent reference: JAX automatic differentiation --------------------------------------


def test_matches_jax_autodiff():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    jnp = jax.numpy

    x, y = batch(n=16, d=6, k=4, seed=3)
    model = mlp([6, 9, 7, 4], "relu", seed=3)
    loss = SoftmaxCrossEntropy()
    ours_loss = loss.forward(model.forward(x), y)
    model.backward(loss.backward())

    params = [{"W": jnp.array(l.params["W"]), "b": jnp.array(l.params["b"])} for l in model.layers if l.params]

    def jax_loss(ps):  # the same network written as a plain function, differentiated by JAX
        h = jnp.array(x)
        for i, p in enumerate(ps):
            h = h @ p["W"] + p["b"]
            if i < len(ps) - 1:
                h = jnp.maximum(h, 0)
        logp = jax.nn.log_softmax(h)
        return -logp[jnp.arange(len(y)), y].mean()

    jax_value, jax_grads = jax.value_and_grad(jax_loss)(params)
    assert ours_loss == pytest.approx(float(jax_value), abs=1e-12)
    ours = [l for l in model.layers if l.params]
    for layer, g in zip(ours, jax_grads, strict=True):
        np.testing.assert_allclose(layer.grads["W"], np.asarray(g["W"]), rtol=0, atol=1e-12)
        np.testing.assert_allclose(layer.grads["b"], np.asarray(g["b"]), rtol=0, atol=1e-12)


# --- numerics ----------------------------------------------------------------------------------


def test_softmax_is_stable_for_huge_logits():
    z = np.array([[1000.0, 1001.0, 1002.0], [-1000.0, 0.0, 1000.0]])
    p = softmax(z)
    assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1)
    assert np.isfinite(SoftmaxCrossEntropy().forward(z, np.array([2, 0])))


def test_sigmoid_does_not_overflow():
    out = Sigmoid().forward(np.array([[-1000.0, 0.0, 1000.0]]))
    assert np.allclose(out, [[0.0, 0.5, 1.0]])


def test_init_scales():
    rng = np.random.default_rng(0)
    assert Linear(400, 400, "he", rng).params["W"].std() == pytest.approx(np.sqrt(2 / 400), rel=0.05)
    assert Linear(400, 400, "xavier", rng).params["W"].std() == pytest.approx(np.sqrt(1 / 400), rel=0.05)
    with pytest.raises(ValueError):
        Linear(2, 2, "zeros")


# --- optimizers ------------------------------------------------------------------------------------


def _one_param_model(value):
    layer = Linear(1, 1, rng=np.random.default_rng(0))
    layer.params["W"][:] = value
    layer.params["b"][:] = 0
    return Sequential(layer), layer


def test_sgd_step_and_momentum():
    model, layer = _one_param_model(1.0)
    opt = SGD(model, lr=0.1, momentum=0.9)
    layer.grads = {"W": np.array([[2.0]]), "b": np.zeros(1)}
    opt.step()
    assert layer.params["W"][0, 0] == pytest.approx(1.0 - 0.1 * 2.0)
    opt.step()  # velocity = 0.9 * (-0.2) - 0.2 = -0.38
    assert layer.params["W"][0, 0] == pytest.approx(0.8 - 0.38)


def test_adam_first_step_is_lr_sized_thanks_to_bias_correction():
    model, layer = _one_param_model(1.0)
    opt = Adam(model, lr=0.01)
    layer.grads = {"W": np.array([[123.0]]), "b": np.zeros(1)}
    opt.step()
    # Without bias correction the first step would be ~0.1 * lr / sqrt(0.001) ≈ 3 * lr.
    assert layer.params["W"][0, 0] == pytest.approx(1.0 - 0.01, abs=1e-6)


# --- end to end -----------------------------------------------------------------------------------


def test_scaling_uses_training_statistics_only():
    data = load_digits()
    assert np.allclose(data.x_train.mean(axis=0), 0, atol=1e-9)
    assert not np.allclose(data.x_test.mean(axis=0), 0, atol=1e-3)  # test set is scaled, not re-centred


def test_learns_handwritten_digits():
    data = load_digits()
    model = mlp([64, 64, 10], seed=0)
    fit(model, Adam(model, 1e-3), data, epochs=20)
    _, acc = evaluate(model, data.x_test, data.y_test)
    assert acc > 0.95


def test_can_overfit_a_tiny_batch():
    """Classic sanity check: a working net must memorise 20 examples perfectly."""
    data = load_digits()
    x, y = data.x_train[:20], data.y_train[:20]
    model, loss = mlp([64, 64, 10], seed=0), SoftmaxCrossEntropy()
    opt = Adam(model, 1e-2)
    for _ in range(200):
        loss.forward(model.forward(x), y)
        model.backward(loss.backward())
        opt.step()
    assert (model.predict(x) == y).all()
