"""Optimizer and training update equations."""

from __future__ import annotations

from typing import Any

import numpy as np

from .utils import ensure_numpy


def gradient_descent_update(param: Any, grad: Any, lr: float) -> np.ndarray:
    """Update a parameter with ``param - lr * grad``."""
    return ensure_numpy(param) - lr * ensure_numpy(grad)


def weight_update(weight: Any, grad: Any, lr: float) -> np.ndarray:
    """Update weights using a gradient descent step."""
    return gradient_descent_update(weight, grad, lr)


def bias_update(bias: Any, grad: Any, lr: float) -> np.ndarray:
    """Update biases using a gradient descent step."""
    return gradient_descent_update(bias, grad, lr)


def average_gradient(grads: Any) -> np.ndarray:
    """Average a collection of gradients."""
    return np.mean(ensure_numpy(grads, dtype=float), axis=0)


def momentum_update(velocity: Any, grad: Any, beta: float = 0.9) -> np.ndarray:
    """Update momentum velocity with ``beta * v + (1 - beta) * grad``."""
    return beta * ensure_numpy(velocity) + (1.0 - beta) * ensure_numpy(grad)


def adam_first_moment(prev_m: Any, grad: Any, beta1: float = 0.9) -> np.ndarray:
    """Update Adam's first moment estimate."""
    return beta1 * ensure_numpy(prev_m) + (1.0 - beta1) * ensure_numpy(grad)


def adam_second_moment(prev_v: Any, grad: Any, beta2: float = 0.999) -> np.ndarray:
    """Update Adam's second moment estimate."""
    g = ensure_numpy(grad)
    return beta2 * ensure_numpy(prev_v) + (1.0 - beta2) * (g**2)


def adam_update(
    param: Any,
    grad: Any,
    m: Any,
    v: Any,
    t: int,
    lr: float = 0.001,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one Adam update and return ``(new_param, new_m, new_v)``."""
    new_m = adam_first_moment(m, grad, beta1)
    new_v = adam_second_moment(v, grad, beta2)
    m_hat = new_m / (1.0 - beta1**t)
    v_hat = new_v / (1.0 - beta2**t)
    new_param = ensure_numpy(param) - lr * m_hat / (np.sqrt(v_hat) + eps)
    return new_param, new_m, new_v


def weight_decay(param: Any, lr: float, decay: float) -> np.ndarray:
    """Apply decoupled weight decay, ``param - lr * decay * param``."""
    return ensure_numpy(param) - lr * decay * ensure_numpy(param)


def l2_regularization_loss(weights: Any, lambda_: float) -> float:
    """Compute ``lambda * sum(weights**2)``."""
    w = ensure_numpy(weights, dtype=float)
    return float(lambda_ * np.sum(w**2))


def l1_regularization_loss(weights: Any, lambda_: float) -> float:
    """Compute ``lambda * sum(abs(weights))``."""
    return float(lambda_ * np.sum(np.abs(ensure_numpy(weights, dtype=float))))


def dropout_mask(shape: tuple[int, ...], keep_prob: float, seed: int | None = None) -> np.ndarray:
    """Create a random 0/1 dropout mask with the requested keep probability."""
    if not 0.0 < keep_prob <= 1.0:
        raise ValueError("keep_prob must be in (0, 1].")
    rng = np.random.default_rng(seed)
    return (rng.random(shape) < keep_prob).astype(float)


def apply_dropout(x: Any, mask: Any) -> np.ndarray:
    """Apply a dropout mask by elementwise multiplication."""
    return ensure_numpy(x) * ensure_numpy(mask)


def scaled_dropout(x: Any, keep_prob: float, seed: int | None = None) -> np.ndarray:
    """Apply inverted dropout so expected activation size is unchanged."""
    arr = ensure_numpy(x)
    return apply_dropout(arr, dropout_mask(arr.shape, keep_prob, seed)) / keep_prob


def clip_gradient(grad: Any, max_norm: float, eps: float = 1e-12) -> np.ndarray:
    """Clip a gradient so its L2 norm is at most ``max_norm``."""
    g = ensure_numpy(grad, dtype=float)
    norm = np.linalg.norm(g)
    scale = min(1.0, max_norm / (norm + eps))
    return g * scale


def learning_rate_warmup(step: int, max_lr: float, warmup_steps: int) -> float:
    """Linearly increase learning rate during warmup."""
    return float(max_lr * min(step, warmup_steps) / max(warmup_steps, 1))


def linear_lr_decay(step: int, max_lr: float, total_steps: int) -> float:
    """Linearly decay learning rate toward zero."""
    return float(max_lr * max(0.0, 1.0 - step / max(total_steps, 1)))


def cosine_lr_decay(step: int, max_lr: float, min_lr: float, total_steps: int) -> float:
    """Cosine decay from ``max_lr`` to ``min_lr``."""
    t = min(max(step, 0), total_steps) / max(total_steps, 1)
    return float(min_lr + 0.5 * (max_lr - min_lr) * (1.0 + np.cos(np.pi * t)))


def exponential_moving_average(prev: Any, current: Any, alpha: float) -> np.ndarray:
    """Update an exponential moving average."""
    return alpha * ensure_numpy(prev) + (1.0 - alpha) * ensure_numpy(current)


def running_average_loss(prev_loss: float, current_loss: float, alpha: float = 0.98) -> float:
    """Smooth a training loss with an exponential moving average."""
    return float(alpha * prev_loss + (1.0 - alpha) * current_loss)


def unscale_gradient(grad: Any, scale: float) -> np.ndarray:
    """Undo loss scaling by dividing a gradient by the scale."""
    return ensure_numpy(grad, dtype=float) / scale


def cast_precision(x: Any, dtype: Any) -> np.ndarray:
    """Cast an array to a requested NumPy dtype."""
    return ensure_numpy(x).astype(dtype)


def parameter_average(params_list: Any) -> np.ndarray:
    """Average several copies of the same parameter tensor."""
    return np.mean(ensure_numpy(params_list, dtype=float), axis=0)


def accumulate_gradients(grads: Any) -> np.ndarray:
    """Sum gradients across accumulation steps."""
    return np.sum(ensure_numpy(grads, dtype=float), axis=0)


def average_accumulated_gradient(grads: Any) -> np.ndarray:
    """Average gradients across accumulation steps."""
    return average_gradient(grads)
