"""Training loop and accuracy scoring for the tiny transformer."""
from __future__ import annotations

import numpy as np

from .data import DEFAULT_SEQ_LEN, DEFAULT_VOCAB_SIZE, generate_batch
from .model import Adam, TinyTransformer
from .provider import ModelProvider


def train(
    model: TinyTransformer,
    steps: int = 500,
    batch_size: int = 32,
    seq_len: int = DEFAULT_SEQ_LEN,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    seed: int = 0,
    lr: float = 3e-3,
) -> list[float]:
    """Train on freshly sampled batches of the toy recurrence each step.

    Returns the per-step loss history (useful for tests/smoke checks that
    training is actually reducing loss).
    """
    rng = np.random.default_rng(seed)
    optimizer = Adam(model.params, lr=lr)
    history = []
    for _ in range(steps):
        token_ids, targets, loss_mask = generate_batch(rng, batch_size, seq_len, vocab_size)
        loss, grads, _probs = model.loss_and_grads(token_ids, targets, loss_mask)
        optimizer.step(model.params, grads)
        history.append(float(loss))
    return history


def evaluate_accuracy(
    provider: ModelProvider,
    seed: int = 12345,
    batch_size: int = 256,
    seq_len: int = DEFAULT_SEQ_LEN,
    vocab_size: int | None = None,
) -> float:
    """Next-token accuracy on masked positions of a fresh held-out batch."""
    vocab_size = provider.vocab_size if vocab_size is None else vocab_size
    rng = np.random.default_rng(seed)
    token_ids, targets, loss_mask = generate_batch(rng, batch_size, seq_len, vocab_size)
    logits = provider.predict_logits(token_ids)
    predictions = np.argmax(logits[:, :-1, :], axis=-1)
    correct = (predictions == targets) * loss_mask
    return float(correct.sum() / loss_mask.sum())
