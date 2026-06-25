"""Basic neural network layer equations."""

from __future__ import annotations

from typing import Any

import numpy as np

from .utils import ensure_numpy


def linear_layer(x: Any, weight: Any, bias: Any | None = None) -> np.ndarray:
    """Compute a linear layer, using ``XW + b`` for vectors or batches."""
    y = ensure_numpy(x) @ ensure_numpy(weight)
    if bias is not None:
        y = y + ensure_numpy(bias)
    return y


def matrix_multiply_layer(x: Any, weight: Any, bias: Any | None = None) -> np.ndarray:
    """Compute ``XW + b`` for a matrix-multiply layer."""
    return linear_layer(x, weight, bias)


def weighted_sum(inputs: Any, weights: Any, bias: float = 0.0) -> np.ndarray:
    """Compute ``sum(w_i * x_i) + b``."""
    return np.sum(ensure_numpy(inputs) * ensure_numpy(weights), axis=-1) + bias


def residual_add(x: Any, fx: Any) -> np.ndarray:
    """Add a residual connection, ``x + F(x)``."""
    return ensure_numpy(x) + ensure_numpy(fx)


def logits_from_hidden(hidden: Any, vocab_weight: Any, bias: Any | None = None) -> np.ndarray:
    """Project hidden states into vocabulary logits with ``hW + b``."""
    return linear_layer(hidden, vocab_weight, bias)
