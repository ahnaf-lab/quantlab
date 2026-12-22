# quantlab

A CLI that implements INT8 and INT4 weight quantization from scratch in numpy
on a tiny from-scratch transformer, then benchmarks accuracy, memory
footprint, and inferred serving cost across quantization levels, printing a
table and ASCII curve of the tradeoff. Built for engineers who need to
explain, not just quote, why a model was quantized to a given level.

This is being built in milestones. The current milestone implements the
tiny transformer itself and a toy task to score it on — quantization and
benchmarking land in later milestones.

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

Both commands also work without installing, via `python -m quantlab train ...`.

Key training flags: `--vocab-size`, `--seq-len`, `--d-model`, `--n-heads`,
`--d-ff`, `--steps`, `--batch-size`, `--lr`, `--seed`. Run `quantlab train -h`
for the full list.

## What this demonstrates

This milestone lays the foundation the rest of the project builds on. Each
skill below is either implemented now or has the seam it will plug into
already in place:

- **Inference optimization — quantization**: not yet implemented. The model
  weights live in a plain `dict` of numpy arrays
  (`quantlab/model.py:TinyTransformer._init_params`) and are served through a
  `ModelProvider` interface (`quantlab/provider.py:ModelProvider`), so a
  future `QuantizedProvider` can wrap the same weights post-quantization
  without changing any calling code.
- **Inference optimization — KV cache, batching, speculative decoding**: not
  yet implemented; planned for later milestones once quantization is in
  place and there is a serving loop to optimize.
- **Cost optimization — caching, model routing, prompt compression,
  budgets**: not yet implemented; these apply once the CLI is benchmarking
  serving cost across quantization levels, which is a later milestone.

What exists today: a full from-scratch numpy transformer
(`quantlab/model.py:TinyTransformer`) with its own manually-derived forward
and backward passes for layernorm, GELU, and causal multi-head self-attention
(`quantlab/nn.py`, `quantlab/attention.py`) — no autograd library — trained
with a hand-written Adam optimizer (`quantlab/model.py:Adam`) on a
deterministic toy recurrence task (`quantlab/data.py`). This gives later
milestones a model with a real, reproducible full-precision accuracy number
to quantize against and compare.

## Status

Built autonomously, in milestones. Each milestone is gated on its automated
tests passing — `pytest` must be green before the change is considered done.
