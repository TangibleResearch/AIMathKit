"""Small reinforcement learning equations."""

from __future__ import annotations

from typing import Any

import numpy as np

from .utils import ensure_numpy


def reward_sum(rewards: Any) -> float:
    """Sum rewards across a trajectory."""
    return float(np.sum(ensure_numpy(rewards, dtype=float)))


def discounted_return(rewards: Any, gamma: float) -> float:
    """Compute discounted return from a reward sequence."""
    total = 0.0
    for reward in reversed(ensure_numpy(rewards, dtype=float)):
        total = float(reward) + gamma * total
    return float(total)


def value_update(value: float, target: float, alpha: float) -> float:
    """Update a value estimate toward a target."""
    return float(value + alpha * (target - value))


def q_update(q_value: float, reward: float, next_q_values: Any, alpha: float, gamma: float) -> float:
    """Run one Q-learning update."""
    target = reward + gamma * float(np.max(ensure_numpy(next_q_values, dtype=float)))
    return value_update(q_value, target, alpha)


def advantage(return_value: float, value: float) -> float:
    """Compute advantage, ``return - value``."""
    return float(return_value - value)


def policy_probability(action_probs: Any, action: int) -> float:
    """Return the probability of an action under a policy."""
    return float(ensure_numpy(action_probs, dtype=float)[action])


def policy_loss(action_prob: float, advantage_value: float, eps: float = 1e-12) -> float:
    """Compute policy-gradient loss for one action."""
    return float(-np.log(max(action_prob, eps)) * advantage_value)
