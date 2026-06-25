"""Quantization, pruning, LoRA, and compression equations."""

from __future__ import annotations

from typing import Any

import numpy as np

from .utils import ensure_numpy


def quantize_affine(x: Any, scale: float, zero_point: int, qmin: int = 0, qmax: int = 255) -> np.ndarray:
    """Affine-quantize values with ``round(x / scale) + zero_point``."""
    q = np.round(ensure_numpy(x, dtype=float) / scale) + zero_point
    return np.clip(q, qmin, qmax).astype(int)


def dequantize_affine(q: Any, scale: float, zero_point: int) -> np.ndarray:
    """Approximate real values from affine-quantized integers."""
    return scale * (ensure_numpy(q, dtype=float) - zero_point)


def quantization_scale(x: Any, qmax: int = 127) -> float:
    """Choose symmetric quantization scale from max absolute value."""
    max_abs = float(np.max(np.abs(ensure_numpy(x, dtype=float))))
    return max_abs / qmax if max_abs > 0 else 1.0


def quantize_symmetric(x: Any, scale: float | None = None, qmin: int = -128, qmax: int = 127) -> np.ndarray:
    """Symmetrically quantize values around zero."""
    if scale is None:
        scale = quantization_scale(x, qmax=qmax)
    q = np.round(ensure_numpy(x, dtype=float) / scale)
    return np.clip(q, qmin, qmax).astype(int)


def int8_dot_product(qx: Any, qw: Any) -> int:
    """Compute integer dot product for quantized vectors."""
    return int(np.sum(ensure_numpy(qx, dtype=np.int64) * ensure_numpy(qw, dtype=np.int64)))


def low_rank_factorization_reconstruct(a: Any, b: Any) -> np.ndarray:
    """Reconstruct a low-rank matrix product ``A @ B``."""
    return ensure_numpy(a) @ ensure_numpy(b)


def lora_update(weight: Any, a: Any, b: Any, alpha: float = 1.0) -> np.ndarray:
    """Apply a LoRA-style update, ``W + alpha * A @ B``."""
    return ensure_numpy(weight) + alpha * low_rank_factorization_reconstruct(a, b)


def apply_sparsity_mask(weight: Any, mask: Any) -> np.ndarray:
    """Apply a 0/1 sparsity mask to weights."""
    return ensure_numpy(weight) * ensure_numpy(mask)


def prune_small_weights(weight: Any, threshold: float) -> np.ndarray:
    """Set weights with small magnitude to zero."""
    w = ensure_numpy(weight).copy()
    w[np.abs(w) < threshold] = 0
    return w


def compression_ratio(original_size: float, compressed_size: float) -> float:
    """Compute original size divided by compressed size."""
    return float(original_size / compressed_size)
