import numpy as np
import pytest

from quantlab.cli import main
from quantlab.model import TinyTransformer


@pytest.fixture
def saved_model_path(tmp_path):
    model = TinyTransformer(vocab_size=6, seq_len=8, d_model=8, n_heads=2, d_ff=16, seed=0)
    path = str(tmp_path / "model.npz")
    model.save(path)
    return path


def test_eval_defaults_to_full_precision(saved_model_path, capsys):
    code = main(["eval", saved_model_path, "--batch-size", "16"])
    assert code == 0
    out = capsys.readouterr().out
    assert "fp32" in out
    assert "held-out next-token accuracy" in out


@pytest.mark.parametrize("bits,granularity", [(8, "tensor"), (8, "channel"), (4, "tensor"), (4, "channel")])
def test_eval_runs_at_every_quantization_setting(saved_model_path, capsys, bits, granularity):
    code = main([
        "eval", saved_model_path,
        "--batch-size", "16",
        "--bits", str(bits),
        "--granularity", granularity,
    ])
    assert code == 0
    out = capsys.readouterr().out
    assert f"INT{bits}" in out
    assert granularity in out


def test_eval_rejects_unsupported_bit_width(saved_model_path):
    with pytest.raises(SystemExit):
        main(["eval", saved_model_path, "--bits", "16"])


def test_bench_prints_a_table_and_curve_for_every_level(saved_model_path, capsys):
    code = main(["bench", saved_model_path, "--batch-size", "16"])
    assert code == 0
    out = capsys.readouterr().out
    assert "fp32" in out
    assert "INT8/tensor" in out
    assert "INT8/channel" in out
    assert "INT4/tensor" in out
    assert "INT4/channel" in out
    assert "cost/1k tok" in out
    assert "compression" in out
    assert "compression ratio" in out
    assert "A = fp32" in out
