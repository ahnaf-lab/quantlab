import numpy as np

from quantlab.data import generate_batch, generate_sequences


def test_recurrence_is_satisfied():
    rng = np.random.default_rng(0)
    seqs = generate_sequences(rng, batch_size=16, seq_len=10, vocab_size=8)
    assert seqs.shape == (16, 10)
    assert np.all(seqs >= 0) and np.all(seqs < 8)
    for t in range(2, 10):
        expected = (seqs[:, t - 1] + seqs[:, t - 2]) % 8
        assert np.array_equal(seqs[:, t], expected)


def test_generate_batch_is_deterministic_given_seed():
    batch_a = generate_batch(np.random.default_rng(42), batch_size=4, seq_len=6, vocab_size=5)
    batch_b = generate_batch(np.random.default_rng(42), batch_size=4, seq_len=6, vocab_size=5)
    for a, b in zip(batch_a, batch_b):
        assert np.array_equal(a, b)


def test_generate_batch_shapes_and_mask():
    token_ids, targets, loss_mask = generate_batch(np.random.default_rng(1), batch_size=3, seq_len=6, vocab_size=5)
    assert token_ids.shape == (3, 6)
    assert targets.shape == (3, 5)
    assert loss_mask.shape == (3, 5)
    assert np.array_equal(targets, token_ids[:, 1:])
    assert np.all(loss_mask[:, 0] == 0.0)
    assert np.all(loss_mask[:, 1:] == 1.0)
