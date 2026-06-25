"""Embedding, similarity, and retrieval equations."""

from __future__ import annotations

from typing import Any

import numpy as np

from .utils import ensure_numpy


def embedding_lookup(embedding_matrix: Any, token_ids: Any) -> np.ndarray:
    """Look up embedding rows for token ids."""
    return ensure_numpy(embedding_matrix)[ensure_numpy(token_ids, dtype=int)]


def add_positional_embeddings(token_embeddings: Any, position_embeddings: Any) -> np.ndarray:
    """Add token embeddings and position embeddings."""
    return ensure_numpy(token_embeddings) + ensure_numpy(position_embeddings)


def dot_similarity(a: Any, b: Any) -> float:
    """Compute dot-product similarity."""
    return float(np.sum(ensure_numpy(a, dtype=float) * ensure_numpy(b, dtype=float)))


def vector_norm(x: Any) -> float:
    """Compute the L2 norm of a vector."""
    return float(np.sqrt(np.sum(ensure_numpy(x, dtype=float) ** 2)))


def cosine_similarity(a: Any, b: Any, eps: float = 1e-12) -> float:
    """Compute cosine similarity between two vectors."""
    return dot_similarity(a, b) / (vector_norm(a) * vector_norm(b) + eps)


def normalize_vector(x: Any, eps: float = 1e-12) -> np.ndarray:
    """Scale a vector to unit length."""
    arr = ensure_numpy(x, dtype=float)
    return arr / (np.linalg.norm(arr) + eps)


def squared_distance(a: Any, b: Any) -> float:
    """Compute squared Euclidean distance."""
    diff = ensure_numpy(a, dtype=float) - ensure_numpy(b, dtype=float)
    return float(np.sum(diff**2))


def euclidean_distance(a: Any, b: Any) -> float:
    """Compute Euclidean distance."""
    return float(np.sqrt(squared_distance(a, b)))


def retrieval_score(query_embedding: Any, doc_embedding: Any) -> float:
    """Score a document with query/document dot product."""
    return dot_similarity(query_embedding, doc_embedding)


def top_k_retrieval(query_embedding: Any, document_embeddings: Any, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Return top-k document indices and scores by dot product."""
    docs = ensure_numpy(document_embeddings, dtype=float)
    query = ensure_numpy(query_embedding, dtype=float)
    scores = docs @ query
    k = min(k, scores.shape[0])
    indices = np.argsort(scores)[::-1][:k]
    return indices, scores[indices]
