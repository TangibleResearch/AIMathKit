"""Activation functions used by neural networks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from .utils import ensure_numpy


def apply_activation(x: Any, activation_fn: Callable[[Any], Any]) -> Any:
    """Apply an activation function to an input value or array."""
    return activation_fn(x)


def relu(x: Any) -> np.ndarray:
    """Return ``max(0, x)`` element by element."""
    return np.maximum(0, ensure_numpy(x))


def sigmoid(x: Any) -> np.ndarray:
    """Compute a numerically stable sigmoid, ``1 / (1 + exp(-x))``."""
    arr = ensure_numpy(x, dtype=float)
    out = np.empty_like(arr, dtype=float)
    positive = arr >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-arr[positive]))
    exp_x = np.exp(arr[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


def tanh_activation(x: Any) -> np.ndarray:
    """Compute the hyperbolic tangent activation."""
    return np.tanh(ensure_numpy(x))


def gelu(x: Any) -> np.ndarray:
    """Compute the common tanh approximation to GELU."""
    arr = ensure_numpy(x, dtype=float)
    return 0.5 * arr * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (arr + 0.044715 * arr**3)))


def softmax(x: Any, axis: int = -1) -> np.ndarray:
    """Compute softmax along an axis using max subtraction for stability."""
    arr = ensure_numpy(x, dtype=float)
    shifted = arr - np.max(arr, axis=axis, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=axis, keepdims=True)
