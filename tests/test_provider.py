import numpy as np

from quantlab.data import generate_batch
from quantlab.model import TinyTransformer
from quantlab.provider import DeterministicFakeProvider, NumpyTransformerProvider
from quantlab.train import evaluate_accuracy


def test_fake_provider_is_perfect_oracle():
    provider = DeterministicFakeProvider(vocab_size=6)
    accuracy = evaluate_accuracy(provider, seed=7, batch_size=32, seq_len=10, vocab_size=6)
    assert accuracy == 1.0


def test_fake_provider_logits_shape():
    provider = DeterministicFakeProvider(vocab_size=6)
    token_ids, _, _ = generate_batch(np.random.default_rng(0), batch_size=2, seq_len=5, vocab_size=6)
    logits = provider.predict_logits(token_ids)
    assert logits.shape == (2, 5, 6)


def test_numpy_transformer_provider_delegates_to_model():
    model = TinyTransformer(vocab_size=4, seq_len=5, d_model=4, n_heads=2, d_ff=4, seed=0)
    provider = NumpyTransformerProvider(model)
    token_ids = np.array([[0, 1, 2, 3, 1]])
    expected_logits, _ = model.forward(token_ids)
    assert np.array_equal(provider.predict_logits(token_ids), expected_logits)
    assert provider.vocab_size == model.vocab_size
