import numpy as np

from quantlab.data import generate_batch
from quantlab.model import TinyTransformer
from quantlab.provider import (
    DeterministicFakeProvider,
    NumpyTransformerProvider,
    QuantizedTransformerProvider,
)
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


def test_quantized_provider_does_not_mutate_source_model():
    model = TinyTransformer(vocab_size=6, seq_len=8, d_model=8, n_heads=2, d_ff=16, seed=0)
    original_wq = model.params["wq"].copy()
    QuantizedTransformerProvider(model, bits=8, per_channel=True)
    assert np.array_equal(model.params["wq"], original_wq)


def test_quantized_provider_logits_differ_from_full_precision_but_same_shape():
    model = TinyTransformer(vocab_size=6, seq_len=8, d_model=8, n_heads=2, d_ff=16, seed=0)
    fp_provider = NumpyTransformerProvider(model)
    int8_provider = QuantizedTransformerProvider(model, bits=8, per_channel=True)
    token_ids = np.array([[0, 1, 2, 3, 1, 0, 2, 3]])

    fp_logits = fp_provider.predict_logits(token_ids)
    q_logits = int8_provider.predict_logits(token_ids)
    assert q_logits.shape == fp_logits.shape
    assert not np.array_equal(fp_logits, q_logits)


def test_int4_quantization_degrades_more_than_int8():
    model = TinyTransformer(vocab_size=6, seq_len=8, d_model=16, n_heads=2, d_ff=32, seed=1)
    fp_provider = NumpyTransformerProvider(model)
    int8_provider = QuantizedTransformerProvider(model, bits=8, per_channel=True)
    int4_provider = QuantizedTransformerProvider(model, bits=4, per_channel=True)
    token_ids = np.array([[0, 1, 2, 3, 1, 0, 2, 3]])

    fp_logits = fp_provider.predict_logits(token_ids)
    err8 = np.mean(np.abs(fp_logits - int8_provider.predict_logits(token_ids)))
    err4 = np.mean(np.abs(fp_logits - int4_provider.predict_logits(token_ids)))
    assert err4 > err8
