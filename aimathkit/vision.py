"""Simple vision equations for convolution, pooling, and patch embeddings."""

from __future__ import annotations

from typing import Any

import numpy as np

from .utils import ensure_numpy


def conv2d_single_channel(x: Any, kernel: Any) -> np.ndarray:
    """Run valid 2D convolution on one channel."""
    arr = ensure_numpy(x, dtype=float)
    k = ensure_numpy(kernel, dtype=float)
    out_h = arr.shape[0] - k.shape[0] + 1
    out_w = arr.shape[1] - k.shape[1] + 1
    if out_h <= 0 or out_w <= 0:
        raise ValueError("kernel must fit inside input.")
    out = np.empty((out_h, out_w), dtype=float)
    for i in range(out_h):
        for j in range(out_w):
            out[i, j] = np.sum(arr[i : i + k.shape[0], j : j + k.shape[1]] * k)
    return out


def conv2d_multi_channel(x: Any, kernels: Any) -> np.ndarray:
    """Run valid multi-channel convolution and return one map per kernel."""
    arr = ensure_numpy(x, dtype=float)
    ks = ensure_numpy(kernels, dtype=float)
    if arr.ndim == 2:
        arr = arr[..., None]
    if ks.ndim == 3:
        ks = ks[None, ...]
    outputs = []
    for kernel in ks:
        if kernel.shape[-1] != arr.shape[-1]:
            raise ValueError("kernel channels must match input channels.")
        total = None
        for c in range(arr.shape[-1]):
            channel_out = conv2d_single_channel(arr[..., c], kernel[..., c])
            total = channel_out if total is None else total + channel_out
        outputs.append(total)
    return np.stack(outputs, axis=-1)


def max_pool2d(x: Any, pool_size: int = 2, stride: int = 2) -> np.ndarray:
    """Apply 2D max pooling."""
    arr = ensure_numpy(x, dtype=float)
    out_h = (arr.shape[0] - pool_size) // stride + 1
    out_w = (arr.shape[1] - pool_size) // stride + 1
    out = np.empty((out_h, out_w), dtype=float)
    for i in range(out_h):
        for j in range(out_w):
            out[i, j] = np.max(arr[i * stride : i * stride + pool_size, j * stride : j * stride + pool_size])
    return out


def avg_pool2d(x: Any, pool_size: int = 2, stride: int = 2) -> np.ndarray:
    """Apply 2D average pooling."""
    arr = ensure_numpy(x, dtype=float)
    out_h = (arr.shape[0] - pool_size) // stride + 1
    out_w = (arr.shape[1] - pool_size) // stride + 1
    out = np.empty((out_h, out_w), dtype=float)
    for i in range(out_h):
        for j in range(out_w):
            out[i, j] = np.mean(arr[i * stride : i * stride + pool_size, j * stride : j * stride + pool_size])
    return out


def image_patch_embedding(image_patch: Any, weight: Any, bias: Any | None = None) -> np.ndarray:
    """Flatten an image patch and project it with ``flat_patch @ W + b``."""
    y = ensure_numpy(image_patch).reshape(-1) @ ensure_numpy(weight)
    if bias is not None:
        y = y + ensure_numpy(bias)
    return y


def pixel_normalize(x: Any, mean: Any, std: Any, eps: float = 1e-12) -> np.ndarray:
    """Normalize pixels with ``(x - mean) / std``."""
    return (ensure_numpy(x, dtype=float) - ensure_numpy(mean, dtype=float)) / (ensure_numpy(std, dtype=float) + eps)
