"""Attention and Transformer helper equations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from .activations import gelu, softmax
from .layers import linear_layer, residual_add
from .normalization import layer_norm
from .utils import ensure_numpy


def query_projection(x: Any, w_q: Any) -> np.ndarray:
    """Project hidden states into queries."""
    return ensure_numpy(x) @ ensure_numpy(w_q)


def key_projection(x: Any, w_k: Any) -> np.ndarray:
    """Project hidden states into keys."""
    return ensure_numpy(x) @ ensure_numpy(w_k)


def value_projection(x: Any, w_v: Any) -> np.ndarray:
    """Project hidden states into values."""
    return ensure_numpy(x) @ ensure_numpy(w_v)


def attention_scores(q: Any, k: Any) -> np.ndarray:
    """Compute raw attention scores, ``QK^T``."""
    return ensure_numpy(q) @ np.swapaxes(ensure_numpy(k), -1, -2)


def scaled_attention_scores(q: Any, k: Any) -> np.ndarray:
    """Compute attention scores scaled by ``sqrt(d_k)``."""
    q_arr = ensure_numpy(q)
    return attention_scores(q_arr, k) / np.sqrt(q_arr.shape[-1])


def attention_weights(scores: Any) -> np.ndarray:
    """Turn attention scores into probabilities with softmax."""
    return softmax(scores, axis=-1)


def attention_output(weights: Any, v: Any) -> np.ndarray:
    """Combine value vectors with attention weights."""
    return ensure_numpy(weights) @ ensure_numpy(v)


def causal_mask(seq_len: int) -> np.ndarray:
    """Return a boolean mask that hides future token positions."""
    return np.tril(np.ones((seq_len, seq_len), dtype=bool))


def apply_attention_mask(scores: Any, mask: Any, mask_value: float = -np.inf) -> np.ndarray:
    """Set masked-out attention scores to a large negative value."""
    score_arr = ensure_numpy(scores, dtype=float).copy()
    mask_arr = ensure_numpy(mask).astype(bool)
    return np.where(mask_arr, score_arr, mask_value)


def scaled_dot_product_attention(
    q: Any,
    k: Any,
    v: Any,
    causal: bool = False,
    mask: Any | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``softmax(QK^T / sqrt(d_k))V`` and return output plus weights."""
    scores = scaled_attention_scores(q, k)
    if causal:
        seq_len = scores.shape[-1]
        scores = apply_attention_mask(scores, causal_mask(seq_len))
    if mask is not None:
        scores = apply_attention_mask(scores, mask)
    weights = attention_weights(scores)
    return attention_output(weights, v), weights


def multi_head_attention_split(x: Any, num_heads: int) -> np.ndarray:
    """Split the hidden dimension into ``num_heads`` attention heads."""
    arr = ensure_numpy(x)
    if arr.shape[-1] % num_heads != 0:
        raise ValueError("hidden dimension must be divisible by num_heads.")
    head_dim = arr.shape[-1] // num_heads
    return arr.reshape(*arr.shape[:-1], num_heads, head_dim).swapaxes(-3, -2)


def multi_head_concat(heads: Any) -> np.ndarray:
    """Concatenate attention heads back into one hidden dimension."""
    arr = ensure_numpy(heads).swapaxes(-3, -2)
    return arr.reshape(*arr.shape[:-2], arr.shape[-2] * arr.shape[-1])


def feed_forward_network(
    x: Any,
    w1: Any,
    w2: Any,
    b1: Any | None = None,
    b2: Any | None = None,
    activation: Callable[[Any], Any] = gelu,
) -> np.ndarray:
    """Apply a two-layer Transformer feed-forward network."""
    hidden = activation(linear_layer(x, w1, b1))
    return linear_layer(hidden, w2, b2)


def pre_norm_attention_block(
    x: Any,
    attention_fn: Callable[[np.ndarray], Any],
    norm_fn: Callable[[Any], np.ndarray] = layer_norm,
) -> np.ndarray:
    """Apply ``x + Attention(LayerNorm(x))``."""
    normalized = norm_fn(x)
    attention_result = attention_fn(normalized)
    if isinstance(attention_result, tuple):
        attention_result = attention_result[0]
    return residual_add(x, attention_result)


def next_token_probability(logits: Any) -> np.ndarray:
    """Convert logits into next-token probabilities."""
    return softmax(logits, axis=-1)
