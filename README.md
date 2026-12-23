# quantlab

A CLI that implements INT8 and INT4 weight quantization from scratch in numpy
on a tiny from-scratch transformer, then benchmarks accuracy, memory
footprint, and inferred serving cost across quantization levels, printing a
table and ASCII curve of the tradeoff. Built for engineers who need to
explain, not just quote, why a model was quantized to a given level.

This is being built in milestones. So far: the tiny transformer and a toy
task to score it on, from-scratch symmetric INT8/INT4 weight quantization,
a benchmark harness that runs accuracy, memory footprint, and inferred
serving cost across every quantization level, and a report renderer that
turns those results into a CLI table and an ASCII accuracy-vs-compression
curve.

## Install

Requires Python 3.9+.

```bash
pip install -e .
```

The only third-party dependency is `numpy`, used for array/matrix math.
Reimplementing matrix multiplication and broadcasting in pure Python would be
slow and would not make the quantization logic (the actual point of this
project) any clearer, so it is the one exception to an otherwise
dependency-free codebase.

## Usage

Train the tiny transformer on the toy task and save the weights:

```bash
quantlab train --steps 500 --out model.npz
```

Score a saved model's held-out next-token accuracy:

```bash
quantlab eval model.npz
```

Score accuracy under simulated INT8 or INT4 weight quantization instead:

```bash
quantlab eval model.npz --bits 8 --granularity channel
quantlab eval model.npz --bits 4 --granularity tensor
```

`--bits` is `32` (default, full precision), `8`, or `4`. `--granularity` is
`channel` (default, one scale per output channel) or `tensor` (one scale for
the whole weight matrix). Weights are quantized then immediately
dequantized before the forward pass, so the printed accuracy is exactly what
that bit width and granularity would cost in practice.

Benchmark accuracy, memory footprint, and inferred serving cost across every
quantization level in one pass:

```bash
quantlab bench model.npz
```

This prints a table (`fp32`, `INT8/tensor`, `INT8/channel`, `INT4/tensor`,
`INT4/channel`) with accuracy, packed memory footprint in KB, compression
ratio relative to `fp32`, and cost per 1k tokens, followed by an ASCII
scatter plot of accuracy (y-axis) against compression ratio (x-axis, log2
scale so each power-of-two step gets equal space), with a lettered legend
below mapping each plotted point back to its precision level, accuracy,
compression ratio, and cost -- so the tradeoff curve is visible without
reading numbers column by column. Both the table and the plot are a pure
function of the benchmark results, so running `bench` twice against the
same model and seed renders byte-for-byte identical output. Memory is the
actual packed size of the quantized integer codes plus their scales
(`quantlab/quantize.py:QuantizedTensor.nbytes`); cost is modeled as
proportional to that memory footprint, since this model's forward pass is
memory-bandwidth-bound (streaming small weight matrices dominates over the
FLOPs), not measured wall-clock latency -- `quantlab/benchmark.py`
documents the assumption inline.

Both commands also work without installing, via `python -m quantlab train ...`.

Key training flags: `--vocab-size`, `--seq-len`, `--d-model`, `--n-heads`,
`--d-ff`, `--steps`, `--batch-size`, `--lr`, `--seed`. Run `quantlab train -h`
for the full list.

## What this demonstrates

Each skill below is either implemented now or has the seam it will plug into
already in place:

- **Inference optimization — quantization**: implemented from scratch in
  `quantlab/quantize.py`. `quantize_symmetric` rounds weights onto a signed
  symmetric integer grid, per-tensor or per-channel (`axis`-aware scale), for
  INT8 or INT4; `dequantize` reconstructs floats from the stored codes and
  scales. `quantlab/provider.py:QuantizedTransformerProvider` wraps a trained
  `TinyTransformer`, quantizes its weight matrices, and serves the same
  `ModelProvider.predict_logits` contract as the full-precision provider, so
  `quantlab eval --bits {8,4} --granularity {tensor,channel}` scores accuracy
  under each setting with no other code changing. `quantlab/benchmark.py:run_benchmark`
  sweeps every bit width and granularity in one pass and reports accuracy
  alongside packed memory footprint; `quantlab/benchmark.py:format_table` and
  `format_ascii_curve` render those results as a CLI table and a
  deterministic ASCII accuracy-vs-compression scatter plot, surfaced by
  `quantlab bench`.
- **Inference optimization — KV cache, batching, speculative decoding**: not
  yet implemented; planned for later milestones now that there is a serving
  loop (`predict_logits`) to optimize.
- **Cost optimization — caching, model routing, prompt compression,
  budgets**: partially demonstrated. `quantlab/benchmark.py` models serving
  cost per 1k tokens as proportional to memory footprint (a
  memory-bandwidth-bound proxy, documented inline) and reports it alongside
  accuracy via `quantlab bench`, so a quantization level is chosen by its
  cost/accuracy tradeoff rather than quoted in the abstract. Caching, model
  routing, prompt compression, and budgets are not yet implemented and are
  planned for later milestones.

The model underneath: a full from-scratch numpy transformer
(`quantlab/model.py:TinyTransformer`) with its own manually-derived forward
and backward passes for layernorm, GELU, and causal multi-head self-attention
(`quantlab/nn.py`, `quantlab/attention.py`) — no autograd library — trained
with a hand-written Adam optimizer (`quantlab/model.py:Adam`) on a
deterministic toy recurrence task (`quantlab/data.py`). This gives the
quantization comparison a real, reproducible full-precision accuracy number
to measure degradation against.

## Status

Built autonomously, in milestones. Each milestone is gated on its automated
tests passing — `pytest` must be green before the change is considered done.
