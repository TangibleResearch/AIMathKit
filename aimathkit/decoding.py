"""Token decoding and sampling helper functions."""

from __future__ import annotations

from typing import Any

import numpy as np

from .activations import softmax
from .utils import ensure_numpy


def temperature_scale_logits(logits: Any, temperature: float) -> np.ndarray:
    """Scale logits by a sampling temperature."""
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    return ensure_numpy(logits, dtype=float) / temperature


def greedy_decode(probs_or_logits: Any, from_logits: bool = False) -> np.ndarray:
    """Pick the highest-probability token id."""
    values = softmax(probs_or_logits, axis=-1) if from_logits else ensure_numpy(probs_or_logits)
    return np.argmax(values, axis=-1)


def top_k_filter(logits: Any, k: int) -> np.ndarray:
    """Keep only top-k logits and set the rest to ``-inf``."""
    arr = ensure_numpy(logits, dtype=float)
    if k <= 0:
        return np.full_like(arr, -np.inf)
    k = min(k, arr.shape[-1])
    threshold = np.partition(arr, -k, axis=-1)[..., -k, None]
    return np.where(arr >= threshold, arr, -np.inf)


def top_p_filter(logits: Any, p: float) -> np.ndarray:
    """Keep the smallest high-probability token set whose mass reaches ``p``."""
    if not 0.0 < p <= 1.0:
        raise ValueError("p must be in (0, 1].")
    arr = ensure_numpy(logits, dtype=float)
    probs = softmax(arr, axis=-1)
    sorted_idx = np.argsort(probs, axis=-1)[..., ::-1]
    sorted_probs = np.take_along_axis(probs, sorted_idx, axis=-1)
    keep_sorted = np.cumsum(sorted_probs, axis=-1) <= p
    keep_sorted[..., 0] = True
    first_over = np.argmax(np.cumsum(sorted_probs, axis=-1) >= p, axis=-1)
    np.put_along_axis(keep_sorted, np.expand_dims(first_over, -1), True, axis=-1)
    keep = np.zeros_like(keep_sorted, dtype=bool)
    np.put_along_axis(keep, sorted_idx, keep_sorted, axis=-1)
    return np.where(keep, arr, -np.inf)


def renormalize_probs(probs: Any, eps: float = 1e-12) -> np.ndarray:
    """Renormalize probabilities so they sum to 1."""
    arr = ensure_numpy(probs, dtype=float)
    return arr / (np.sum(arr, axis=-1, keepdims=True) + eps)


def repetition_penalty(logits: Any, token_ids: Any, penalty: float) -> np.ndarray:
    """Penalize logits for tokens that have already appeared."""
    if penalty <= 0:
        raise ValueError("penalty must be positive.")
    adjusted = ensure_numpy(logits, dtype=float).copy()
    for token_id in np.unique(ensure_numpy(token_ids, dtype=int)):
        adjusted[..., token_id] = np.where(adjusted[..., token_id] > 0, adjusted[..., token_id] / penalty, adjusted[..., token_id] * penalty)
    return adjusted
