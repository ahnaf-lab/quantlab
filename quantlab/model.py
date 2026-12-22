"""A tiny decoder-only transformer, implemented from scratch in numpy.

One pre-norm block: causal multi-head self-attention + a GELU feedforward
network, each wrapped in a residual connection, followed by a final layernorm
and an output projection to vocabulary logits. Parameters are plain numpy
arrays in a dict so later milestones can read, quantize, and swap them
without touching this module.
"""
from __future__ import annotations

import numpy as np

from .attention import causal_attention_backward, causal_attention_forward
from .nn import (
    cross_entropy_loss,
    gelu_backward,
    gelu_forward,
    layernorm_backward,
    layernorm_forward,
    linear_backward,
    linear_forward,
)


class TinyTransformer:
    """Single-block causal transformer for next-token prediction."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int = 32,
        n_heads: int = 4,
        d_ff: int = 64,
        seed: int = 0,
    ):
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.params = self._init_params(seed)

    def _init_params(self, seed: int) -> dict:
        rng = np.random.default_rng(seed)
        d, v, f, t = self.d_model, self.vocab_size, self.d_ff, self.seq_len

        def proj(fan_in, fan_out):
            bound = np.sqrt(1.0 / fan_in)
            return rng.uniform(-bound, bound, size=(fan_in, fan_out)).astype(np.float64)

        return {
            "emb": rng.normal(0, 0.02, size=(v, d)),
            "pos": rng.normal(0, 0.02, size=(t, d)),
            "ln1_g": np.ones(d), "ln1_b": np.zeros(d),
            "wq": proj(d, d), "bq": np.zeros(d),
            "wk": proj(d, d), "bk": np.zeros(d),
            "wv": proj(d, d), "bv": np.zeros(d),
            "wo": proj(d, d), "bo": np.zeros(d),
            "ln2_g": np.ones(d), "ln2_b": np.zeros(d),
            "w1": proj(d, f), "b1": np.zeros(f),
            "w2": proj(f, d), "b2": np.zeros(d),
            "lnf_g": np.ones(d), "lnf_b": np.zeros(d),
            "wout": proj(d, v), "bout": np.zeros(v),
        }

    def forward(self, token_ids: np.ndarray):
        p = self.params
        b, t = token_ids.shape

        x_tok = p["emb"][token_ids]
        x_pos = p["pos"][:t]
        h0 = x_tok + x_pos

        ln1, c_ln1 = layernorm_forward(h0, p["ln1_g"], p["ln1_b"])
        attn_params = {k: p[k] for k in ("wq", "bq", "wk", "bk", "wv", "bv", "wo", "bo")}
        attn_out, c_attn = causal_attention_forward(ln1, attn_params, self.n_heads)
        h1 = h0 + attn_out

        ln2, c_ln2 = layernorm_forward(h1, p["ln2_g"], p["ln2_b"])
        ff1, c_ff1 = linear_forward(ln2, p["w1"], p["b1"])
        gelu_out, c_gelu = gelu_forward(ff1)
        ff2, c_ff2 = linear_forward(gelu_out, p["w2"], p["b2"])
        h2 = h1 + ff2

        lnf, c_lnf = layernorm_forward(h2, p["lnf_g"], p["lnf_b"])
        logits, c_out = linear_forward(lnf, p["wout"], p["bout"])

        cache = {
            "token_ids": token_ids, "t": t,
            "c_ln1": c_ln1, "c_attn": c_attn,
            "c_ln2": c_ln2, "c_ff1": c_ff1, "c_gelu": c_gelu, "c_ff2": c_ff2,
            "c_lnf": c_lnf, "c_out": c_out,
        }
        return logits, cache

    def backward(self, dlogits: np.ndarray, cache: dict) -> dict:
        grads: dict = {}

        dlnf, grads["wout"], grads["bout"] = linear_backward(dlogits, cache["c_out"])
        dh2, grads["lnf_g"], grads["lnf_b"] = layernorm_backward(dlnf, cache["c_lnf"])

        dff2, grads["w2"], grads["b2"] = linear_backward(dh2, cache["c_ff2"])
        dgelu = gelu_backward(dff2, cache["c_gelu"])
        dln2, grads["w1"], grads["b1"] = linear_backward(dgelu, cache["c_ff1"])
        dh1_from_ff, grads["ln2_g"], grads["ln2_b"] = layernorm_backward(dln2, cache["c_ln2"])
        dh1 = dh2 + dh1_from_ff

        dattn_out, attn_grads = causal_attention_backward(dh1, cache["c_attn"])
        grads.update(attn_grads)
        dln1, grads["ln1_g"], grads["ln1_b"] = layernorm_backward(dattn_out, cache["c_ln1"])
        dh0 = dh1 + dln1

        grads["pos"] = dh0.sum(axis=0)
        demb = np.zeros_like(self.params["emb"])
        np.add.at(demb, cache["token_ids"], dh0)
        grads["emb"] = demb

        return grads

    def loss_and_grads(self, token_ids: np.ndarray, targets: np.ndarray, loss_mask: np.ndarray):
        """targets/loss_mask cover positions 0..T-2 (predicting tokens 1..T-1)."""
        logits, cache = self.forward(token_ids)
        pred_len = targets.shape[1]
        loss, dlogits_valid, probs = cross_entropy_loss(logits[:, :pred_len, :], targets, loss_mask)
        dlogits = np.zeros_like(logits)
        dlogits[:, :pred_len, :] = dlogits_valid
        grads = self.backward(dlogits, cache)
        return loss, grads, probs

    def save(self, path: str) -> None:
        np.savez(
            path,
            vocab_size=self.vocab_size,
            seq_len=self.seq_len,
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_ff=self.d_ff,
            **self.params,
        )

    @classmethod
    def load(cls, path: str) -> "TinyTransformer":
        data = np.load(path)
        model = cls(
            vocab_size=int(data["vocab_size"]),
            seq_len=int(data["seq_len"]),
            d_model=int(data["d_model"]),
            n_heads=int(data["n_heads"]),
            d_ff=int(data["d_ff"]),
        )
        for key in model.params:
            model.params[key] = data[key]
        return model


class Adam:
    """Standard Adam optimizer, applied to a TinyTransformer's param dict."""

    def __init__(self, params: dict, lr: float = 3e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: dict, grads: dict) -> None:
        self.t += 1
        for k in params:
            g = grads[k]
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * (g * g)
            m_hat = self.m[k] / (1 - self.beta1**self.t)
            v_hat = self.v[k] / (1 - self.beta2**self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
