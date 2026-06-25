import numpy as np

from aimathkit import relu, softmax


def test_softmax_sums_to_one():
    probs = softmax([2.0, 1.0, 0.1])
    assert np.isclose(np.sum(probs), 1.0)


def test_relu_handles_negative_values():
    assert np.array_equal(relu([-2, -1, 0, 1]), np.array([0, 0, 0, 1]))
