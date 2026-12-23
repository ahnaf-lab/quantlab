import numpy as np
import pytest

from quantlab.benchmark import (
    DEFAULT_LEVELS,
    BenchmarkResult,
    format_ascii_curve,
    format_table,
    run_benchmark,
)
from quantlab.model import TinyTransformer


@pytest.fixture
def tiny_model():
    return TinyTransformer(vocab_size=6, seq_len=8, d_model=8, n_heads=2, d_ff=16, seed=0)


def test_run_benchmark_covers_every_default_level(tiny_model):
    results = run_benchmark(tiny_model, batch_size=16)
    assert len(results) == len(DEFAULT_LEVELS)
    assert [(r.bits, r.granularity) for r in results] == list(DEFAULT_LEVELS)


def test_accuracy_is_a_valid_probability(tiny_model):
    results = run_benchmark(tiny_model, batch_size=16)
    for r in results:
        assert 0.0 <= r.accuracy <= 1.0


def test_fp32_is_the_cost_and_memory_baseline(tiny_model):
    results = run_benchmark(tiny_model, batch_size=16)
    fp32 = results[0]
    assert fp32.bits == 32
    assert fp32.cost_per_1k_tokens == pytest.approx(1.0)


def test_lower_bit_width_shrinks_memory_and_cost(tiny_model):
    results = run_benchmark(tiny_model, batch_size=16)
    by_label = {r.label: r for r in results}

    fp32 = by_label["fp32"]
    int8 = by_label["INT8/tensor"]
    int4 = by_label["INT4/tensor"]

    # Quantizing to fewer bits must shrink both memory footprint and the
    # cost figure derived from it -- that is the entire point of the
    # tradeoff this benchmark exists to quantify.
    assert int8.memory_bytes < fp32.memory_bytes
    assert int4.memory_bytes < int8.memory_bytes
    assert int8.cost_per_1k_tokens < fp32.cost_per_1k_tokens
    assert int4.cost_per_1k_tokens < int8.cost_per_1k_tokens

    # Cost is derived directly from the memory ratio.
    assert int8.cost_per_1k_tokens == pytest.approx(int8.memory_bytes / fp32.memory_bytes)

    # Compression ratio is memory's inverse relative to the fp32 baseline.
    assert fp32.compression_ratio == pytest.approx(1.0)
    assert int8.compression_ratio == pytest.approx(fp32.memory_bytes / int8.memory_bytes)
    assert int4.compression_ratio > int8.compression_ratio


def test_channel_granularity_never_increases_memory_over_tensor(tiny_model):
    results = run_benchmark(tiny_model, batch_size=16)
    by_label = {r.label: r for r in results}
    # Per-channel stores one scale per output channel instead of one for
    # the whole tensor, so it can only ever cost a handful of extra floats,
    # not change the dominant packed-code size.
    assert by_label["INT8/channel"].memory_bytes >= by_label["INT8/tensor"].memory_bytes


def test_run_benchmark_accepts_a_level_subset_in_any_order(tiny_model):
    results = run_benchmark(tiny_model, levels=((4, "channel"), (32, None)), batch_size=16)
    assert len(results) == 2
    assert results[0].label == "INT4/channel"
    assert results[1].label == "fp32"
    assert results[1].cost_per_1k_tokens == pytest.approx(1.0)


def test_format_table_lists_every_result_and_a_header():
    results = [BenchmarkResult(32, None, 0.5, 1000, 1.0, 1.0)]
    table = format_table(results)
    assert "precision" in table
    assert "accuracy" in table
    assert "compression" in table
    assert "fp32" in table


def test_format_ascii_curve_places_a_marker_per_result_and_a_legend():
    low = BenchmarkResult(4, "tensor", 0.1, 500, 0.5, compression_ratio=2.0)
    high = BenchmarkResult(32, None, 0.9, 1000, 1.0, compression_ratio=1.0)
    curve = format_ascii_curve([low, high], width=20, height=10)
    lines = curve.splitlines()
    plot_lines = lines[:10]
    # One marker (A, B, ...) plotted somewhere in the grid per result.
    assert sum(line.count("A") for line in plot_lines) == 1
    assert sum(line.count("B") for line in plot_lines) == 1
    # Higher accuracy must place its marker nearer the top of the plot.
    row_of_a = next(i for i, line in enumerate(plot_lines) if "A" in line)
    row_of_b = next(i for i, line in enumerate(plot_lines) if "B" in line)
    assert row_of_b < row_of_a
    # Legend below the grid explains each marker.
    assert "A = INT4/tensor" in curve
    assert "B = fp32" in curve


def test_format_ascii_curve_is_deterministic_for_fixed_results():
    results = [
        BenchmarkResult(32, None, 0.5, 1000, 1.0, compression_ratio=1.0),
        BenchmarkResult(8, "channel", 0.45, 260, 0.26, compression_ratio=3.85),
    ]
    assert format_ascii_curve(results) == format_ascii_curve(results)


def test_format_ascii_curve_handles_empty_results():
    assert format_ascii_curve([]) == ""
