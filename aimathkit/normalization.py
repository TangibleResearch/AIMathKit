"""Normalization equations for arrays and features."""

from __future__ import annotations

from typing import Any

import numpy as np

from .utils import ensure_numpy


def feature_mean(x: Any, axis: int = -1, keepdims: bool = True) -> np.ndarray:
    """Compute feature mean along an axis."""
    return np.mean(ensure_numpy(x, dtype=float), axis=axis, keepdims=keepdims)


def feature_variance(x: Any, axis: int = -1, keepdims: bool = True) -> np.ndarray:
    """Compute feature variance along an axis."""
    arr = ensure_numpy(x, dtype=float)
    mean = np.mean(arr, axis=axis, keepdims=True)
    var = np.mean((arr - mean) ** 2, axis=axis, keepdims=True)
    return var if keepdims else np.squeeze(var, axis=axis)


def layer_norm(x: Any, gamma: Any | None = None, beta: Any | None = None, eps: float = 1e-5) -> np.ndarray:
    """Normalize the last feature dimension, then optionally scale and shift."""
    arr = ensure_numpy(x, dtype=float)
    normalized = (arr - feature_mean(arr)) / np.sqrt(feature_variance(arr) + eps)
    if gamma is not None:
        normalized = normalized * ensure_numpy(gamma)
    if beta is not None:
        normalized = normalized + ensure_numpy(beta)
    return normalized


def batch_norm(x: Any, gamma: Any | None = None, beta: Any | None = None, eps: float = 1e-5) -> np.ndarray:
    """Normalize using batch statistics over the first axis."""
    arr = ensure_numpy(x, dtype=float)
    axes = (0,) if arr.ndim == 1 else tuple(range(arr.ndim - 1))
    mean = np.mean(arr, axis=axes, keepdims=True)
    var = np.var(arr, axis=axes, keepdims=True)
    normalized = (arr - mean) / np.sqrt(var + eps)
    if gamma is not None:
        normalized = normalized * ensure_numpy(gamma)
    if beta is not None:
        normalized = normalized + ensure_numpy(beta)
    return normalized
