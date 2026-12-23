"""Benchmark harness across quantization levels.

Measures three things for each (bits, granularity) setting: held-out
accuracy (``quantlab/train.py:evaluate_accuracy``), serving memory
footprint, and inferred cost per 1k generated tokens -- then renders a
table and an ASCII accuracy-vs-compression plot so the tradeoff can be
read at a glance instead of quoted from a vendor datasheet.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .model import TinyTransformer
from .provider import NumpyTransformerProvider, QuantizedTransformerProvider
from .train import evaluate_accuracy

# Real fp32 storage is 4 bytes/element. The model's own arrays are numpy
# float64 internally (8 bytes), but that is an implementation detail of this
# toy codebase, not what a real fp32 deployment would ship, so memory and
# cost are both computed against the 4-byte fp32 baseline a real server
# would use.
FP32_BYTES_PER_ELEMENT = 4

# This tiny model's forward pass is memory-bandwidth-bound, not
# compute-bound: at batch size 1 the matmuls are small enough that the
# dominant per-token cost is streaming the weight matrices out of memory,
# not the FLOPs. So serving cost is modeled as proportional to memory
# footprint relative to the fp32 baseline -- halving the bytes moved per
# token roughly halves cost at a fixed throughput. This is a simplified,
# clearly-labeled proxy, not a measured wall-clock benchmark.
BASELINE_COST_PER_1K_TOKENS = 1.0

# (bits, granularity) levels evaluated by default; granularity is ignored
# when bits == 32 (no quantization happens).
DEFAULT_LEVELS = (
    (32, None),
    (8, "tensor"),
    (8, "channel"),
    (4, "tensor"),
    (4, "channel"),
)


@dataclass
class BenchmarkResult:
    bits: int
    granularity: str | None
    accuracy: float
    memory_bytes: int
    cost_per_1k_tokens: float
    compression_ratio: float = 1.0

    @property
    def label(self) -> str:
        if self.bits == 32:
            return "fp32"
        return f"INT{self.bits}/{self.granularity}"


def _param_memory_bytes(params: dict) -> int:
    """Memory footprint of a param dict in bytes, fp32-equivalent sizing.

    Accepts either a plain-float param dict (as on ``TinyTransformer``) or
    the mixed ``QuantizedTensor``/float dict produced by
    ``quantlab/quantize.py:quantize_params``. ``QuantizedTensor`` entries
    report their own packed size via ``nbytes``; everything else is sized
    as fp32, since biases and layernorm params are never quantized.
    """
    total = 0
    for value in params.values():
        if hasattr(value, "codes"):
            total += value.nbytes
        else:
            total += value.size * FP32_BYTES_PER_ELEMENT
    return total


def run_benchmark(
    model: TinyTransformer,
    levels=DEFAULT_LEVELS,
    seed: int = 12345,
    batch_size: int = 256,
) -> list[BenchmarkResult]:
    """Evaluate ``model`` at each (bits, granularity) setting in ``levels``.

    Cost is reported relative to the model's own fp32 memory footprint
    (computed directly, independent of level order), so ``levels`` may be
    passed in any order or subset.
    """
    baseline_memory = _param_memory_bytes(model.params)
    results = []
    for bits, granularity in levels:
        if bits == 32:
            provider = NumpyTransformerProvider(model)
            memory_bytes = baseline_memory
        else:
            provider = QuantizedTransformerProvider(
                model, bits=bits, per_channel=(granularity == "channel")
            )
            memory_bytes = _param_memory_bytes(provider.quantized_params)
        accuracy = evaluate_accuracy(
            provider,
            seed=seed,
            batch_size=batch_size,
            seq_len=model.seq_len,
            vocab_size=model.vocab_size,
        )
        cost = BASELINE_COST_PER_1K_TOKENS * (memory_bytes / baseline_memory)
        compression_ratio = baseline_memory / memory_bytes
        results.append(
            BenchmarkResult(bits, granularity, accuracy, memory_bytes, cost, compression_ratio)
        )
    return results


def format_table(results: list) -> str:
    header = (
        f"{'precision':<14}{'accuracy':>10}{'memory (KB)':>14}"
        f"{'compression':>14}{'cost/1k tok':>14}"
    )
    lines = [header, "-" * len(header)]
    for r in results:
        lines.append(
            f"{r.label:<14}{r.accuracy:>10.4f}{r.memory_bytes / 1024:>14.2f}"
            f"{r.compression_ratio:>13.2f}x{r.cost_per_1k_tokens:>14.4f}"
        )
    return "\n".join(lines)


# Markers assigned to plotted points in order, so each level in a benchmark
# run gets a stable, distinct symbol regardless of its accuracy or
# compression ratio (up to 10 points; DEFAULT_LEVELS has 5).
_POINT_MARKERS = "ABCDEFGHIJ"


def format_ascii_curve(results: list, width: int = 50, height: int = 12) -> str:
    """Plot accuracy (y-axis) against compression ratio (x-axis) as an ASCII
    scatter plot, one marker per result, with a legend mapping each marker
    back to its precision level, accuracy, and compression ratio.

    The compression axis is laid out in log2 space (ratios are naturally
    powers of two: 1x, 2x, 4x, 8x...), so equal bit-width steps occupy equal
    horizontal space instead of bunching up at the low end. Point placement
    is a pure function of each result's (compression_ratio, accuracy), so
    the same benchmark results always render the same plot.
    """
    if not results:
        return ""

    log_ratios = [math.log2(max(r.compression_ratio, 1e-9)) for r in results]
    lo, hi = min(log_ratios), max(log_ratios)
    span = (hi - lo) or 1.0

    grid = [[" "] * width for _ in range(height)]
    positions = []
    for i, (r, lx) in enumerate(zip(results, log_ratios)):
        marker = _POINT_MARKERS[i % len(_POINT_MARKERS)]
        col = round((lx - lo) / span * (width - 1))
        row = round((1.0 - r.accuracy) * (height - 1))
        col = min(max(col, 0), width - 1)
        row = min(max(row, 0), height - 1)
        grid[row][col] = marker
        positions.append((marker, r))

    lines = []
    for row_idx, row in enumerate(grid):
        acc_tick = 1.0 - row_idx / (height - 1)
        lines.append(f"{acc_tick:>5.2f} |{''.join(row)}")
    lines.append(" " * 6 + "+" + "-" * width)
    lines.append(" " * 6 + "compression ratio (log2 scale) -->")
    lines.append("")
    for marker, r in positions:
        lines.append(
            f"  {marker} = {r.label:<14} acc={r.accuracy:.3f} "
            f"compression={r.compression_ratio:.2f}x cost={r.cost_per_1k_tokens:.3f}"
        )
    return "\n".join(lines)
