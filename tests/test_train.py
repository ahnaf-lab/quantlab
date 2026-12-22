from quantlab.model import TinyTransformer
from quantlab.provider import NumpyTransformerProvider
from quantlab.train import evaluate_accuracy, train


def test_training_reduces_loss():
    model = TinyTransformer(vocab_size=6, seq_len=10, d_model=16, n_heads=2, d_ff=32, seed=0)
    history = train(model, steps=200, batch_size=32, seq_len=10, vocab_size=6, seed=0, lr=5e-3)
    early = sum(history[:10]) / 10
    late = sum(history[-10:]) / 10
    assert late < early


def test_training_learns_the_recurrence_above_chance():
    model = TinyTransformer(vocab_size=6, seq_len=10, d_model=16, n_heads=2, d_ff=32, seed=0)
    train(model, steps=400, batch_size=32, seq_len=10, vocab_size=6, seed=0, lr=5e-3)
    provider = NumpyTransformerProvider(model)
    accuracy = evaluate_accuracy(provider, seed=999, batch_size=256, seq_len=10, vocab_size=6)
    # chance level is 1/6 ~= 0.167; a trained model should clear that easily
    assert accuracy > 0.5
