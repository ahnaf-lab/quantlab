"""Provider interface the rest of the CLI programs against.

``ModelProvider`` is the seam quantization (milestone 2+) plugs into: a
quantized provider implements the same ``predict_logits`` contract as the
full-precision one, so benchmarking code never has to know which it is
talking to. Tests exercise that contract with ``DeterministicFakeProvider``,
a cheap oracle for this project's toy recurrence task, instead of running a
full trained model.
"""
from __future__ import annotations

import copy
from abc import ABC, abstractmethod

import numpy as np

from .model import TinyTransformer
from .quantize import dequantize_params, quantize_params


class ModelProvider(ABC):
    """Common interface for anything that can score next-token logits."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        ...

    @abstractmethod
    def predict_logits(self, token_ids: np.ndarray) -> np.ndarray:
        """Return logits of shape (batch, seq_len, vocab_size)."""


class NumpyTransformerProvider(ModelProvider):
    """Wraps a trained (or untrained) TinyTransformer."""

    def __init__(self, model: TinyTransformer):
        self.model = model

    @property
    def vocab_size(self) -> int:
        return self.model.vocab_size

    def predict_logits(self, token_ids: np.ndarray) -> np.ndarray:
        logits, _cache = self.model.forward(token_ids)
        return logits


class QuantizedTransformerProvider(ModelProvider):
    """Serves a TinyTransformer whose weights have been quantized then
    immediately dequantized back to float, simulating INT8/INT4 weight-only
    quantization's effect on accuracy without a real integer matmul kernel.

    ``self.quantized_params`` keeps the actual ``QuantizedTensor`` codes and
    scales (not just the dequantized floats used for the forward pass), so
    callers can measure packed memory footprint via
    ``QuantizedTensor.nbytes``.
    """

    def __init__(self, model: TinyTransformer, bits: int, per_channel: bool = False):
        self.bits = bits
        self.per_channel = per_channel
        self.quantized_params = quantize_params(model.params, bits=bits, per_channel=per_channel)
        self.model = copy.copy(model)
        self.model.params = dequantize_params(self.quantized_params)

    @property
    def vocab_size(self) -> int:
        return self.model.vocab_size

    def predict_logits(self, token_ids: np.ndarray) -> np.ndarray:
        logits, _cache = self.model.forward(token_ids)
        return logits


class DeterministicFakeProvider(ModelProvider):
    """Oracle for the modular-recurrence task, with no model weights at all.

    Given ``x[0..t]`` it returns a one-hot (as large logits) prediction for
    ``(x[t] + x[t-1]) mod vocab_size`` -- the exact rule the real data was
    generated with. Used in tests so the provider interface and downstream
    code (accuracy scoring, later quantization comparisons) can be exercised
    quickly and deterministically, without training or loading a model.
    """

    def __init__(self, vocab_size: int):
        self._vocab_size = vocab_size

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def predict_logits(self, token_ids: np.ndarray) -> np.ndarray:
        b, t = token_ids.shape
        v = self._vocab_size
        logits = np.full((b, t, v), -1e9, dtype=np.float64)
        for i in range(t):
            if i == 0:
                predicted = np.zeros(b, dtype=np.int64)
            else:
                prev1 = token_ids[:, i]
                prev2 = token_ids[:, i - 1]
                predicted = (prev1 + prev2) % v
            logits[np.arange(b), i, predicted] = 1e9
        return logits
