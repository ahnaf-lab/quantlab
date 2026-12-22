import numpy as np

from quantlab import nn

from ._gradcheck import numeric_grad


def _rand(*shape, seed=0):
    return np.random.default_rng(seed).normal(size=shape)


def test_linear_forward_shape_and_values():
    x = np.array([[1.0, 2.0]])
    w = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    b = np.array([0.5, 0.5, 0.5])
    y, _ = nn.linear_forward(x, w, b)
    assert y.shape == (1, 3)
    assert np.allclose(y, [[1.5, 2.5, 3.5]])


def test_linear_backward_matches_numeric_gradient():
    x = _rand(2, 3, seed=1)
    w = _rand(3, 4, seed=2)
    b = _rand(4, seed=3)
    dy = _rand(2, 4, seed=4)

    def loss():
        y, _ = nn.linear_forward(x, w, b)
        return float((y * dy).sum())

    _, cache = nn.linear_forward(x, w, b)
    dx, dw, db = nn.linear_backward(dy, cache)

    assert np.allclose(dx, numeric_grad(loss, x), atol=1e-5)
    assert np.allclose(dw, numeric_grad(loss, w), atol=1e-5)
    assert np.allclose(db, numeric_grad(loss, b), atol=1e-5)


def test_layernorm_backward_matches_numeric_gradient():
    x = _rand(2, 3, 4, seed=5)
    gamma = _rand(4, seed=6)
    beta = _rand(4, seed=7)
    dy = _rand(2, 3, 4, seed=8)

    def loss():
        y, _ = nn.layernorm_forward(x, gamma, beta)
        return float((y * dy).sum())

    _, cache = nn.layernorm_forward(x, gamma, beta)
    dx, dgamma, dbeta = nn.layernorm_backward(dy, cache)

    assert np.allclose(dx, numeric_grad(loss, x), atol=1e-4)
    assert np.allclose(dgamma, numeric_grad(loss, gamma), atol=1e-4)
    assert np.allclose(dbeta, numeric_grad(loss, beta), atol=1e-4)

    # layernorm output should have ~zero mean / unit variance before affine
    xhat, _, _ = cache
    assert np.allclose(xhat.mean(axis=-1), 0.0, atol=1e-8)
    assert np.allclose(xhat.var(axis=-1), 1.0, atol=1e-3)


def test_gelu_backward_matches_numeric_gradient():
    x = _rand(3, 5, seed=9)
    dy = _rand(3, 5, seed=10)

    def loss():
        y, _ = nn.gelu_forward(x)
        return float((y * dy).sum())

    _, cache = nn.gelu_forward(x)
    dx = nn.gelu_backward(dy, cache)
    assert np.allclose(dx, numeric_grad(loss, x), atol=1e-5)


def test_softmax_sums_to_one():
    x = _rand(4, 6, seed=11)
    probs = nn.softmax(x, axis=-1)
    assert np.allclose(probs.sum(axis=-1), 1.0)
    assert np.all(probs >= 0)


def test_cross_entropy_loss_and_gradient():
    logits = _rand(2, 3, 5, seed=12)
    targets = np.array([[0, 1, 2], [3, 4, 0]])
    mask = np.array([[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]])

    def loss_fn():
        loss, _, _ = nn.cross_entropy_loss(logits, targets, mask)
        return loss

    loss, dlogits, probs = nn.cross_entropy_loss(logits, targets, mask)
    assert loss > 0
    assert np.allclose(probs.sum(axis=-1), 1.0)
    # masked-out position contributes no gradient
    assert np.allclose(dlogits[0, 0], 0.0)
    assert np.allclose(dlogits, numeric_grad(loss_fn, logits), atol=1e-4)
