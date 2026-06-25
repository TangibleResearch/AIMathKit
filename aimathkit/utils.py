"""Shared helper utilities for AI Math Kit."""

from __future__ import annotations

from typing import Any

import numpy as np


def ensure_numpy(x: Any, dtype: Any | None = None) -> np.ndarray:
    """Return ``x`` as a NumPy array, optionally with a requested dtype."""
    return np.asarray(x, dtype=dtype)


def safe_divide(numerator: Any, denominator: Any, eps: float = 1e-12) -> np.ndarray:
    """Divide while adding a tiny epsilon to avoid zero denominators."""
    return ensure_numpy(numerator) / (ensure_numpy(denominator) + eps)


def bytes_to_kb(num_bytes: int | float) -> float:
    """Convert bytes to kibibytes."""
    return float(num_bytes) / 1024.0


def bytes_to_mb(num_bytes: int | float) -> float:
    """Convert bytes to mebibytes."""
    return float(num_bytes) / (1024.0**2)


def bytes_to_gb(num_bytes: int | float) -> float:
    """Convert bytes to gibibytes."""
    return float(num_bytes) / (1024.0**3)
