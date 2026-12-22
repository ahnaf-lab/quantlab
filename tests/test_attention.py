import numpy as np

from quantlab.attention import causal_attention_backward, causal_attention_forward

from ._gradcheck import numeric_grad


def _make_params(d_model, seed=0):
    rng = np.random.default_rng(seed)
    names = ["wq", "bq", "wk", "bk", "wv", "bv", "wo", "bo"]
    params = {}
    for i, name in enumerate(names):
        shape = (d_model, d_model) if name.startswith("w") else (d_model,)
        params[name] = rng.normal(scale=0.3, size=shape)
    return params


def test_attention_output_shape():
    b, t, d, h = 2, 5, 8, 2
    x = np.random.default_rng(1).normal(size=(b, t, d))
    params = _make_params(d, seed=2)
    out, _cache = causal_attention_forward(x, params, n_heads=h)
    assert out.shape == (b, t, d)


def test_causal_mask_blocks_future_tokens():
    b, t, d, h = 1, 4, 8, 2
    rng = np.random.default_rng(3)
    x = rng.normal(size=(b, t, d))
    params = _make_params(d, seed=4)
    out_full, _ = causal_attention_forward(x, params, n_heads=h)

    # changing a future token must not change an earlier position's output
    x_perturbed = x.copy()
    x_perturbed[:, -1, :] += 100.0
    out_perturbed, _ = causal_attention_forward(x_perturbed, params, n_heads=h)
    assert np.allclose(out_full[:, :-1, :], out_perturbed[:, :-1, :], atol=1e-8)
    assert not np.allclose(out_full[:, -1, :], out_perturbed[:, -1, :])


def test_attention_backward_matches_numeric_gradient():
    b, t, d, h = 2, 4, 6, 3
    rng = np.random.default_rng(5)
    x = rng.normal(scale=0.5, size=(b, t, d))
    params = _make_params(d, seed=6)
    dy = rng.normal(scale=0.5, size=(b, t, d))

    def loss():
        out, _ = causal_attention_forward(x, params, n_heads=h)
        return float((out * dy).sum())

    out, cache = causal_attention_forward(x, params, n_heads=h)
    dx, grads = causal_attention_backward(dy, cache)

    assert np.allclose(dx, numeric_grad(loss, x), atol=1e-4)
    for name in ("wq", "wk", "wv", "wo"):
        assert np.allclose(grads[name], numeric_grad(loss, params[name]), atol=1e-4), name
