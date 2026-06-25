"""Loss functions for learning and language models."""

from __future__ import annotations

from typing import Any

import numpy as np

from .activations import softmax
from .utils import ensure_numpy


def cross_entropy(y_true: Any, y_pred: Any, eps: float = 1e-12) -> float:
    """Compute cross entropy ``-sum(y_true * log(y_pred))``."""
    true = ensure_numpy(y_true, dtype=float)
    pred = np.clip(ensure_numpy(y_pred, dtype=float), eps, 1.0)
    return float(-np.sum(true * np.log(pred)))


def mean_squared_error(y_true: Any, y_pred: Any) -> float:
    """Compute the mean of squared prediction errors."""
    diff = ensure_numpy(y_true, dtype=float) - ensure_numpy(y_pred, dtype=float)
    return float(np.mean(diff**2))


def mean_absolute_error(y_true: Any, y_pred: Any) -> float:
    """Compute the mean absolute prediction error."""
    diff = ensure_numpy(y_true, dtype=float) - ensure_numpy(y_pred, dtype=float)
    return float(np.mean(np.abs(diff)))


def mini_batch_loss(losses: Any) -> float:
    """Average individual losses into one mini-batch loss."""
    return float(np.mean(ensure_numpy(losses, dtype=float)))


def language_model_loss(log_probs_or_probs: Any, target_ids: Any, from_logits: bool = False) -> float:
    """Compute negative log likelihood for target token ids."""
    values = ensure_numpy(log_probs_or_probs, dtype=float)
    targets = ensure_numpy(target_ids, dtype=int)
    probs = softmax(values, axis=-1) if from_logits else values
    flat_probs = probs.reshape(-1, probs.shape[-1])
    flat_targets = targets.reshape(-1)
    chosen = flat_probs[np.arange(flat_targets.size), flat_targets]
    return float(-np.sum(np.log(np.clip(chosen, 1e-12, 1.0))))


def scale_loss(loss: float, scale: float) -> float:
    """Multiply a loss by a scalar, as in mixed precision training."""
    return float(loss * scale)
