import numpy as np

from aimathkit import accuracy, f1_score, precision, recall, top_k_retrieval


def test_accuracy_precision_recall_f1():
    assert np.isclose(accuracy([1, 0, 1], [1, 1, 1]), 2 / 3)
    p = precision(8, 2)
    r = recall(8, 4)
    f1 = f1_score(p, r)
    assert np.isclose(p, 0.8)
    assert np.isclose(r, 2 / 3)
    assert np.isclose(f1, 2 * p * r / (p + r))


def test_top_k_retrieval_returns_k_results():
    indices, scores = top_k_retrieval([1.0, 0.0], [[0.1, 0.0], [0.9, 0.1], [0.4, 1.0]], k=2)
    assert len(indices) == 2
    assert len(scores) == 2
