"""Toy formal-language task used to train and score the tiny transformer.

Each sequence is a modular Fibonacci-style recurrence over a small
vocabulary: ``x[0]`` and ``x[1]`` are drawn uniformly at random, and
``x[t] = (x[t-1] + x[t-2]) mod vocab_size`` for ``t >= 2``. The model is
trained as a causal language model to predict ``x[t+1]`` from ``x[0..t]``.
The task is fully deterministic given a seed, needs genuine attention over
the previous two positions (not just a bigram), and has a clean ceiling
accuracy of 100%, which makes it a reliable, reproducible yardstick for
later milestones that compare full-precision vs. quantized accuracy.
"""
from __future__ import annotations

import numpy as np

DEFAULT_VOCAB_SIZE = 8
DEFAULT_SEQ_LEN = 16


def generate_sequences(rng: np.random.Generator, batch_size: int, seq_len: int, vocab_size: int) -> np.ndarray:
    seqs = np.zeros((batch_size, seq_len), dtype=np.int64)
    seqs[:, 0] = rng.integers(0, vocab_size, size=batch_size)
    seqs[:, 1] = rng.integers(0, vocab_size, size=batch_size)
    for t in range(2, seq_len):
        seqs[:, t] = (seqs[:, t - 1] + seqs[:, t - 2]) % vocab_size
    return seqs


def generate_batch(rng: np.random.Generator, batch_size: int, seq_len: int = DEFAULT_SEQ_LEN, vocab_size: int = DEFAULT_VOCAB_SIZE):
    """Return (token_ids, targets, loss_mask) for one training/eval batch.

    token_ids: (B, seq_len) input tokens.
    targets:   (B, seq_len - 1) next-token labels, i.e. token_ids shifted left by one.
    loss_mask: (B, seq_len - 1) of 0/1; position 0 is masked out because
               predicting x[1] from x[0] alone is pure chance, not a
               learnable part of the recurrence.
    """
    seqs = generate_sequences(rng, batch_size, seq_len, vocab_size)
    token_ids = seqs
    targets = seqs[:, 1:]
    loss_mask = np.ones_like(targets, dtype=np.float64)
    loss_mask[:, 0] = 0.0
    return token_ids, targets, loss_mask
