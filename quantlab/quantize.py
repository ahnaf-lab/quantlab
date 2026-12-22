"""Symmetric weight quantization, implemented from scratch in numpy.

This is weight-only, simulated ("fake") quantization: weights are rounded to
a fixed-point integer grid and immediately dequantized back to float before
any matmul, so the math can be verified without a hardware INT kernel. The
same ``QuantizedTensor`` codes and scales are what a real INT8/INT4 kernel
would store, so the accuracy and memory-footprint numbers computed from them
(``quantlab/quantize.py:QuantizedTensor.nbytes``, used by later milestones)
reflect what a real deployment would see.

Per-tensor quantization uses one scale for the whole array; per-channel uses
one scale per output channel (the last axis of a ``(fan_in, fan_out)`` weight
matrix), which tracks outliers in any single channel without wasting range on
the rest of the tensor -- the standard tradeoff in LLM weight quantization.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Weight matrices and embedding tables that are large enough, and numerous
# enough, to be worth quantizing. Biases and layernorm gain/bias are 1-D,
# tiny, and disproportionately sensitive to rounding, so real quantization
# schemes (and this one) leave them in full precision.
QUANTIZABLE_KEYS = {"emb", "pos", "wq", "wk", "wv", "wo", "w1", "w2", "wout"}


def qmax_for_bits(bits: int) -> int:
    """Largest magnitude representable by a signed symmetric n-bit code."""
    if bits < 2:
        raise ValueError("bits must be at least 2")
    return 2 ** (bits - 1) - 1


@dataclass
class QuantizedTensor:
    """Integer codes plus the scale(s) needed to dequantize them.

    ``codes`` are stored in an ``int8`` container regardless of ``bits``
    (numpy has no int4 dtype); ``bits`` records the true bit width so
    ``nbytes`` reports the packed size an INT4 kernel would actually use.
    """

    codes: np.ndarray
    scale: np.ndarray
    bits: int
    per_channel: bool

    @property
    def shape(self) -> tuple:
        return self.codes.shape

    @property
    def nbytes(self) -> int:
        """Packed storage size in bytes: codes at ``bits`` width, plus scales at float64."""
        code_bits = self.codes.size * self.bits
        code_bytes = (code_bits + 7) // 8
        return code_bytes + self.scale.nbytes


def quantize_symmetric(w: np.ndarray, bits: int, per_channel: bool = False) -> QuantizedTensor:
    """Round ``w`` onto a signed symmetric n-bit integer grid.

    Per-tensor: scale = max(|w|) / qmax, one float for the whole array.
    Per-channel: one scale per column (last axis), broadcasting against w.
    Values are clipped to [-qmax, qmax] after rounding, so extreme outliers
    saturate instead of wrapping.
    """
    qmax = qmax_for_bits(bits)
    if per_channel:
        reduce_axes = tuple(range(w.ndim - 1))
        amax = np.max(np.abs(w), axis=reduce_axes, keepdims=True)
    else:
        amax = np.array(np.max(np.abs(w)))
    scale = np.where(amax > 0, amax / qmax, 1.0)
    codes = np.clip(np.round(w / scale), -qmax, qmax).astype(np.int8)
    return QuantizedTensor(codes=codes, scale=scale, bits=bits, per_channel=per_channel)


def dequantize(qt: QuantizedTensor) -> np.ndarray:
    """Reconstruct a float array from integer codes and scale(s)."""
    return qt.codes.astype(np.float64) * qt.scale


def quantize_params(params: dict, bits: int, per_channel: bool = False) -> dict:
    """Quantize every weight/embedding matrix in a param dict.

    Biases and layernorm params (anything not in ``QUANTIZABLE_KEYS``) pass
    through unchanged. Returns a dict mixing ``QuantizedTensor`` (for
    quantized entries) and plain ``np.ndarray`` (for everything else).
    """
    out = {}
    for key, value in params.items():
        if key in QUANTIZABLE_KEYS:
            out[key] = quantize_symmetric(value, bits=bits, per_channel=per_channel)
        else:
            out[key] = value
    return out


def dequantize_params(quantized: dict) -> dict:
    """Inverse of ``quantize_params``: floats back out, ready for a forward pass."""
    return {
        key: dequantize(value) if isinstance(value, QuantizedTensor) else value
        for key, value in quantized.items()
    }
