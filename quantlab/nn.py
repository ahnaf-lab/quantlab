"""Primitive tensor operations with manual forward/backward passes.

Every op returns ``(output, cache)`` on the forward pass and consumes that
cache on the backward pass. There is no autograd engine here: gradients are
derived by hand and composed explicitly in ``model.py``. This keeps every
floating-point operation that touches model weights visible in plain numpy,
which is the point of the project -- later milestones quantize these same
weights and need to reason about exactly what each op does.
"""
from __future__ import annotations

import numpy as np

_GELU_C = 0.7978845608028654  # sqrt(2 / pi)


def linear_forward(x: np.ndarray, w: np.ndarray, b: np.ndarray):
    y = x @ w + b
    return y, (x, w)


def linear_backward(dy: np.ndarray, cache):
    x, w = cache
    flat_x = x.reshape(-1, x.shape[-1])
    flat_dy = dy.reshape(-1, dy.shape[-1])
    dx = (dy @ w.T).reshape(x.shape)
    dw = flat_x.T @ flat_dy
    db = flat_dy.sum(axis=0)
    return dx, dw, db


def layernorm_forward(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    std = np.sqrt(var + eps)
    xhat = (x - mu) / std
    y = gamma * xhat + beta
    return y, (xhat, std, gamma)


def layernorm_backward(dy: np.ndarray, cache):
    xhat, std, gamma = cache
    reduce_axes = tuple(range(dy.ndim - 1))
    dgamma = (dy * xhat).sum(axis=reduce_axes)
    dbeta = dy.sum(axis=reduce_axes)
    dxhat = dy * gamma
    dx = (
        dxhat
        - dxhat.mean(axis=-1, keepdims=True)
        - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True)
    ) / std
    return dx, dgamma, dbeta


def gelu_forward(x: np.ndarray):
    u = _GELU_C * (x + 0.044715 * x**3)
    t = np.tanh(u)
    y = 0.5 * x * (1.0 + t)
    return y, (x, t)


def gelu_backward(dy: np.ndarray, cache):
    x, t = cache
    du_dx = _GELU_C * (1.0 + 3 * 0.044715 * x**2)
    dy_dx = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t**2) * du_dx
    return dy * dy_dx


def softmax(x: np.ndarray, axis: int = -1):
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


def cross_entropy_loss(logits: np.ndarray, targets: np.ndarray, mask: np.ndarray):
    """Masked softmax cross-entropy over the last axis of ``logits``.

    logits: (..., vocab). targets: (...) integer class ids. mask: (...) of
    0/1, same leading shape as targets; positions with mask==0 do not
    contribute to the loss or gradient.
    """
    probs = softmax(logits, axis=-1)
    flat_probs = probs.reshape(-1, probs.shape[-1])
    flat_targets = targets.reshape(-1)
    flat_mask = mask.reshape(-1).astype(np.float64)

    n_valid = max(flat_mask.sum(), 1.0)
    picked = flat_probs[np.arange(flat_targets.shape[0]), flat_targets]
    nll = -np.log(np.clip(picked, 1e-12, None)) * flat_mask
    loss = nll.sum() / n_valid

    dlogits = flat_probs.copy()
    dlogits[np.arange(flat_targets.shape[0]), flat_targets] -= 1.0
    dlogits *= flat_mask[:, None] / n_valid
    dlogits = dlogits.reshape(logits.shape)
    return loss, dlogits, probs
