import numpy as np

from quantlab.model import TinyTransformer

from ._gradcheck import numeric_grad


def _tiny_model(seed=0):
    return TinyTransformer(vocab_size=4, seq_len=5, d_model=4, n_heads=2, d_ff=4, seed=seed)


def test_forward_shapes():
    model = _tiny_model()
    token_ids = np.array([[0, 1, 2, 3, 1], [1, 2, 3, 0, 2]])
    logits, _cache = model.forward(token_ids)
    assert logits.shape == (2, 5, 4)


def test_loss_and_grads_matches_numeric_gradient():
    model = _tiny_model(seed=1)
    token_ids = np.array([[0, 1, 2, 3, 1], [1, 2, 3, 0, 2]])
    targets = token_ids[:, 1:]
    loss_mask = np.ones_like(targets, dtype=np.float64)
    loss_mask[:, 0] = 0.0

    loss, grads, _probs = model.loss_and_grads(token_ids, targets, loss_mask)
    assert loss > 0

    def loss_fn():
        l, _, _ = model.loss_and_grads(token_ids, targets, loss_mask)
        return l

    for name in ("emb", "wq", "w1", "wout", "ln1_g"):
        analytic = grads[name]
        numeric = numeric_grad(loss_fn, model.params[name], eps=1e-4)
        assert np.allclose(analytic, numeric, atol=1e-2, rtol=1e-2), name


def test_save_and_load_roundtrip(tmp_path):
    model = _tiny_model(seed=2)
    token_ids = np.array([[0, 1, 2, 3, 1]])
    logits_before, _ = model.forward(token_ids)

    path = tmp_path / "model.npz"
    model.save(str(path))
    loaded = TinyTransformer.load(str(path))
    logits_after, _ = loaded.forward(token_ids)

    assert np.allclose(logits_before, logits_after)
    assert loaded.vocab_size == model.vocab_size
    assert loaded.seq_len == model.seq_len
