"""Causal multi-head self-attention, forward and backward, from scratch."""
from __future__ import annotations

import numpy as np

from .nn import linear_backward, linear_forward, softmax


def _split_heads(x: np.ndarray, n_heads: int) -> np.ndarray:
    b, t, d = x.shape
    head_dim = d // n_heads
    return x.reshape(b, t, n_heads, head_dim).transpose(0, 2, 1, 3)


def _merge_heads(x: np.ndarray) -> np.ndarray:
    b, h, t, hd = x.shape
    return x.transpose(0, 2, 1, 3).reshape(b, t, h * hd)


def causal_attention_forward(x: np.ndarray, params: dict, n_heads: int):
    b, t, d = x.shape
    head_dim = d // n_heads
    scale = 1.0 / np.sqrt(head_dim)

    q, cache_q = linear_forward(x, params["wq"], params["bq"])
    k, cache_k = linear_forward(x, params["wk"], params["bk"])
    v, cache_v = linear_forward(x, params["wv"], params["bv"])

    qh = _split_heads(q, n_heads)
    kh = _split_heads(k, n_heads)
    vh = _split_heads(v, n_heads)

    logits = (qh @ kh.transpose(0, 1, 3, 2)) * scale
    causal_mask = np.triu(np.ones((t, t), dtype=bool), k=1)
    logits = np.where(causal_mask, -np.inf, logits)

    attn = softmax(logits, axis=-1)
    ctx = attn @ vh
    merged = _merge_heads(ctx)

    out, cache_o = linear_forward(merged, params["wo"], params["bo"])

    cache = (qh, kh, vh, attn, scale, n_heads, cache_q, cache_k, cache_v, cache_o)
    return out, cache


def causal_attention_backward(dout: np.ndarray, cache):
    qh, kh, vh, attn, scale, n_heads, cache_q, cache_k, cache_v, cache_o = cache

    dmerged, dwo, dbo = linear_backward(dout, cache_o)
    dctx = _split_heads(dmerged, n_heads)

    dattn = dctx @ vh.transpose(0, 1, 3, 2)
    dvh = attn.transpose(0, 1, 3, 2) @ dctx

    dlogits = attn * (dattn - (attn * dattn).sum(axis=-1, keepdims=True))

    dqh = (dlogits @ kh) * scale
    dkh = (dlogits.transpose(0, 1, 3, 2) @ qh) * scale

    dq = _merge_heads(dqh)
    dk = _merge_heads(dkh)
    dv = _merge_heads(dvh)

    dx_q, dwq, dbq = linear_backward(dq, cache_q)
    dx_k, dwk, dbk = linear_backward(dk, cache_k)
    dx_v, dwv, dbv = linear_backward(dv, cache_v)

    dx = dx_q + dx_k + dx_v
    grads = {
        "wq": dwq, "bq": dbq,
        "wk": dwk, "bk": dbk,
        "wv": dwv, "bv": dbv,
        "wo": dwo, "bo": dbo,
    }
    return dx, grads
