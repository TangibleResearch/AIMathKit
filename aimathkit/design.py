"""Model architecture parameter-count equations."""

from __future__ import annotations


def linear_layer_params(input_dim: int, output_dim: int, bias: bool = True) -> int:
    """Count parameters in a dense linear layer."""
    return int(input_dim * output_dim + (output_dim if bias else 0))


def attention_params(hidden_dim: int) -> int:
    """Count parameters for Q, K, V, and output projections."""
    return int(4 * hidden_dim**2)


def mlp_params(hidden_dim: int, ff_dim: int) -> int:
    """Count parameters in a two-matrix MLP block."""
    return int(2 * hidden_dim * ff_dim)


def transformer_block_params(hidden_dim: int, ff_dim: int) -> int:
    """Count parameters in a simplified Transformer block."""
    return int(attention_params(hidden_dim) + mlp_params(hidden_dim, ff_dim))


def transformer_params(layers: int, hidden_dim: int, ff_dim: int, vocab_size: int) -> int:
    """Estimate Transformer parameters including token embeddings."""
    return int(layers * transformer_block_params(hidden_dim, ff_dim) + vocab_size * hidden_dim)
