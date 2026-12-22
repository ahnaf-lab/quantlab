import numpy as np
import pytest

from quantlab.quantize import (
    QuantizedTensor,
    dequantize,
    dequantize_params,
    qmax_for_bits,
    quantize_params,
    quantize_symmetric,
)


def test_qmax_for_bits():
    assert qmax_for_bits(8) == 127
    assert qmax_for_bits(4) == 7
    with pytest.raises(ValueError):
        qmax_for_bits(1)


def test_per_tensor_round_trip_error_bounded_by_scale():
    rng = np.random.default_rng(0)
    w = rng.normal(0, 1.0, size=(16, 24))
    qt = quantize_symmetric(w, bits=8, per_channel=False)

    assert qt.scale.shape == ()
    recon = dequantize(qt)
    max_err = np.max(np.abs(w - recon))
    # Worst-case rounding error is half a quantization step.
    assert max_err <= qt.scale.item() / 2 + 1e-9
    # Quantization should not be a no-op nor wildly wrong.
    assert max_err > 0
    assert np.allclose(w, recon, atol=qt.scale.item())


def test_int4_is_coarser_than_int8():
    rng = np.random.default_rng(1)
    w = rng.normal(0, 1.0, size=(32, 32))
    qt8 = quantize_symmetric(w, bits=8, per_channel=False)
    qt4 = quantize_symmetric(w, bits=4, per_channel=False)

    err8 = np.mean(np.abs(w - dequantize(qt8)))
    err4 = np.mean(np.abs(w - dequantize(qt4)))
    assert err4 > err8
    # INT4 codes must fit in the int4 symmetric range even though the
    # container dtype is int8.
    assert qt4.codes.max() <= 7
    assert qt4.codes.min() >= -7


def test_codes_are_clipped_to_representable_range():
    w = np.array([[1.0, 2.0, 1000.0, -1000.0]])
    qt = quantize_symmetric(w, bits=8, per_channel=False)
    qmax = qmax_for_bits(8)
    assert qt.codes.max() == qmax
    assert qt.codes.min() == -qmax


def test_per_channel_uses_independent_scale_per_column():
    w = np.array([
        [1.0, 100.0],
        [-1.0, -100.0],
        [0.5, 50.0],
    ])
    qt = quantize_symmetric(w, bits=8, per_channel=True)

    assert qt.scale.shape == (1, 2)
    # Second column has 100x the range of the first, so its scale must be
    # roughly 100x larger -- a single per-tensor scale would blow up error
    # on the small column.
    ratio = qt.scale[0, 1] / qt.scale[0, 0]
    assert ratio == pytest.approx(100.0, rel=1e-6)

    recon = dequantize(qt)
    assert np.max(np.abs(w - recon)) < 1.0


def test_per_channel_beats_per_tensor_when_channels_have_different_scale():
    rng = np.random.default_rng(2)
    small_col = rng.normal(0, 1.0, size=(64, 1))
    big_col = rng.normal(0, 50.0, size=(64, 1))
    w = np.concatenate([small_col, big_col], axis=1)

    per_tensor = quantize_symmetric(w, bits=8, per_channel=False)
    per_channel = quantize_symmetric(w, bits=8, per_channel=True)

    err_tensor = np.mean(np.abs(w - dequantize(per_tensor))[:, 0])
    err_channel = np.mean(np.abs(w - dequantize(per_channel))[:, 0])
    # The small column is starved of precision under a shared per-tensor
    # scale dominated by the big column; per-channel should do far better.
    assert err_channel < err_tensor


def test_all_zero_tensor_does_not_divide_by_zero():
    w = np.zeros((4, 4))
    qt = quantize_symmetric(w, bits=8, per_channel=False)
    assert np.all(qt.codes == 0)
    assert np.all(np.isfinite(dequantize(qt)))


def test_quantize_params_skips_biases_and_norms():
    params = {
        "wq": np.random.default_rng(3).normal(size=(8, 8)),
        "bq": np.zeros(8),
        "ln1_g": np.ones(8),
        "ln1_b": np.zeros(8),
    }
    quantized = quantize_params(params, bits=8, per_channel=True)

    assert isinstance(quantized["wq"], QuantizedTensor)
    assert isinstance(quantized["bq"], np.ndarray)
    assert isinstance(quantized["ln1_g"], np.ndarray)
    # Unquantized entries must be untouched (same object or value).
    assert np.array_equal(quantized["bq"], params["bq"])

    restored = dequantize_params(quantized)
    assert restored["wq"].shape == params["wq"].shape
    assert np.array_equal(restored["bq"], params["bq"])


def test_nbytes_reports_packed_int4_smaller_than_int8():
    w = np.random.default_rng(4).normal(size=(64, 64))
    qt8 = quantize_symmetric(w, bits=8, per_channel=True)
    qt4 = quantize_symmetric(w, bits=4, per_channel=True)
    assert qt4.nbytes < qt8.nbytes
