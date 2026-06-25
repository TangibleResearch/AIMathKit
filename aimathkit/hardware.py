"""Hardware, memory, throughput, and cost estimation equations."""

from __future__ import annotations


def kv_cache_size(batch: int, seq_len: int, layers: int, heads: int, head_dim: int, bytes_per_value: int) -> int:
    """Estimate KV cache bytes for keys and values."""
    return int(batch * seq_len * layers * 2 * heads * head_dim * bytes_per_value)


def activation_memory(batch: int, seq_len: int, hidden_dim: int, layers: int, bytes_per_value: int) -> int:
    """Estimate activation memory in bytes."""
    return int(batch * seq_len * hidden_dim * layers * bytes_per_value)


def matmul_flops(m: int, n: int, k: int) -> int:
    """Estimate dense matrix multiply FLOPs as ``2mnk``."""
    return int(2 * m * n * k)


def training_compute_estimate(parameters: int, tokens: int) -> int:
    """Estimate training compute as ``6 * parameters * tokens``."""
    return int(6 * parameters * tokens)


def parameter_memory(parameters: int, bytes_per_parameter: int) -> int:
    """Compute parameter memory in bytes."""
    return int(parameters * bytes_per_parameter)


def tokens_per_second(tokens: int, seconds: float) -> float:
    """Compute generated or processed tokens per second."""
    return float(tokens / seconds)


def latency_per_token(seconds: float, tokens: int) -> float:
    """Compute seconds per token."""
    return float(seconds / tokens)


def utilization(used_compute: float, available_compute: float) -> float:
    """Compute compute utilization."""
    return float(used_compute / available_compute)


def memory_bandwidth_time(bytes_moved: int, bandwidth_bytes_per_second: float) -> float:
    """Compute time to move bytes at a given bandwidth."""
    return float(bytes_moved / bandwidth_bytes_per_second)


def arithmetic_intensity(flops: float, bytes_moved: int) -> float:
    """Compute FLOPs per byte moved."""
    return float(flops / bytes_moved)


def cache_hit_rate(cache_hits: int, total_requests: int) -> float:
    """Compute cache hit fraction."""
    return float(cache_hits / total_requests)


def cache_miss_rate(hit_rate_value: float) -> float:
    """Compute ``1 - hit_rate``."""
    return float(1.0 - hit_rate_value)


def tokens_per_dollar(total_tokens: int, cost: float) -> float:
    """Compute tokens processed per dollar."""
    return float(total_tokens / cost)
