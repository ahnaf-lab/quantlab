"""Command-line entry point for quantlab.

Wires up training and evaluation of the tiny transformer, including
evaluating accuracy under INT8/INT4 weight quantization via ``eval --bits``,
and ``bench``, which runs that evaluation across every quantization level
and prints a memory/cost/accuracy table and ASCII curve.
"""
from __future__ import annotations

import argparse
import sys

from .benchmark import DEFAULT_LEVELS, format_ascii_curve, format_table, run_benchmark
from .data import DEFAULT_SEQ_LEN, DEFAULT_VOCAB_SIZE
from .model import TinyTransformer
from .provider import NumpyTransformerProvider, QuantizedTransformerProvider
from .train import evaluate_accuracy, train


def _add_common_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)


def cmd_train(args: argparse.Namespace) -> int:
    model = TinyTransformer(
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        seed=args.seed,
    )
    history = train(
        model,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        vocab_size=args.vocab_size,
        seed=args.seed,
        lr=args.lr,
    )
    provider = NumpyTransformerProvider(model)
    accuracy = evaluate_accuracy(provider, seq_len=args.seq_len, vocab_size=args.vocab_size)
    print(f"final training loss: {history[-1]:.4f}")
    print(f"held-out next-token accuracy: {accuracy:.4f}")
    model.save(args.out)
    print(f"saved model to {args.out}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    model = TinyTransformer.load(args.model_path)
    if args.bits == 32:
        provider = NumpyTransformerProvider(model)
    else:
        provider = QuantizedTransformerProvider(
            model, bits=args.bits, per_channel=(args.granularity == "channel")
        )
    accuracy = evaluate_accuracy(
        provider,
        seed=args.seed,
        batch_size=args.batch_size,
        seq_len=model.seq_len,
        vocab_size=model.vocab_size,
    )
    if args.bits == 32:
        print("precision: fp32 (no quantization)")
    else:
        print(f"precision: INT{args.bits}, per-{args.granularity} scales")
    print(f"held-out next-token accuracy: {accuracy:.4f}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    model = TinyTransformer.load(args.model_path)
    results = run_benchmark(
        model, levels=DEFAULT_LEVELS, seed=args.seed, batch_size=args.batch_size
    )
    print(format_table(results))
    print()
    print(format_ascii_curve(results))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="quantlab", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="train the tiny transformer on the toy task")
    _add_common_model_args(train_parser)
    train_parser.add_argument("--steps", type=int, default=500)
    train_parser.add_argument("--batch-size", type=int, default=32)
    train_parser.add_argument("--lr", type=float, default=3e-3)
    train_parser.add_argument("--out", type=str, default="model.npz")
    train_parser.set_defaults(func=cmd_train)

    eval_parser = subparsers.add_parser("eval", help="score held-out accuracy of a saved model")
    eval_parser.add_argument("model_path", type=str)
    eval_parser.add_argument("--seed", type=int, default=12345)
    eval_parser.add_argument("--batch-size", type=int, default=256)
    eval_parser.add_argument(
        "--bits", type=int, choices=(32, 8, 4), default=32,
        help="weight precision to evaluate at; 32 skips quantization",
    )
    eval_parser.add_argument(
        "--granularity", type=str, choices=("tensor", "channel"), default="channel",
        help="one scale per tensor, or one scale per output channel",
    )
    eval_parser.set_defaults(func=cmd_eval)

    bench_parser = subparsers.add_parser(
        "bench", help="benchmark accuracy, memory footprint, and inferred cost across quantization levels"
    )
    bench_parser.add_argument("model_path", type=str)
    bench_parser.add_argument("--seed", type=int, default=12345)
    bench_parser.add_argument("--batch-size", type=int, default=256)
    bench_parser.set_defaults(func=cmd_bench)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
