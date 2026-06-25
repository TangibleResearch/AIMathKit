"""Metrics for classification, language modeling, and training size."""

from __future__ import annotations

from typing import Any

import numpy as np

from .utils import ensure_numpy


def accuracy(y_true: Any, y_pred: Any) -> float:
    """Compute the fraction of predictions that are correct."""
    true = ensure_numpy(y_true)
    pred = ensure_numpy(y_pred)
    if pred.ndim > true.ndim:
        pred = np.argmax(pred, axis=-1)
    return float(np.mean(true == pred))


def error_rate(accuracy_value: float) -> float:
    """Compute ``1 - accuracy``."""
    return float(1.0 - accuracy_value)


def precision(tp: float, fp: float, eps: float = 1e-12) -> float:
    """Compute precision, ``TP / (TP + FP)``."""
    return float(tp / (tp + fp + eps))


def recall(tp: float, fn: float, eps: float = 1e-12) -> float:
    """Compute recall, ``TP / (TP + FN)``."""
    return float(tp / (tp + fn + eps))


def f1_score(precision_value: float, recall_value: float, eps: float = 1e-12) -> float:
    """Compute F1 from precision and recall."""
    return float(2.0 * precision_value * recall_value / (precision_value + recall_value + eps))


def perplexity(loss: float) -> float:
    """Convert cross-entropy loss to perplexity."""
    return float(np.exp(loss))


def sequence_log_probability(probs: Any, token_ids: Any, eps: float = 1e-12) -> float:
    """Sum log probabilities for a sequence of target token ids."""
    p = ensure_numpy(probs, dtype=float)
    ids = ensure_numpy(token_ids, dtype=int).reshape(-1)
    flat = p.reshape(-1, p.shape[-1])
    return float(np.sum(np.log(np.clip(flat[np.arange(ids.size), ids], eps, 1.0))))


def average_log_probability(probs: Any, token_ids: Any, eps: float = 1e-12) -> float:
    """Average log probabilities for target token ids."""
    ids = ensure_numpy(token_ids, dtype=int).reshape(-1)
    return float(sequence_log_probability(probs, ids, eps) / max(ids.size, 1))


def tokens_per_batch(batch_size: int, sequence_length: int) -> int:
    """Compute total tokens in one batch."""
    return int(batch_size * sequence_length)


def steps_per_epoch(dataset_size: int, batch_size: int) -> int:
    """Compute mini-batch steps needed for one epoch."""
    return int(np.ceil(dataset_size / batch_size))


def total_tokens(batch_size: int, sequence_length: int, steps: int) -> int:
    """Compute total processed tokens."""
    return int(batch_size * sequence_length * steps)


def effective_batch_size(micro_batch: int, grad_accum_steps: int, num_devices: int) -> int:
    """Compute global batch size under gradient accumulation."""
    return int(micro_batch * grad_accum_steps * num_devices)
