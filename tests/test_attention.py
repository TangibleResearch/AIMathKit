import numpy as np

from aimathkit import scaled_dot_product_attention


def test_scaled_dot_product_attention_output_shape():
    q = np.ones((2, 3, 4))
    k = np.ones((2, 3, 4))
    v = np.ones((2, 3, 5))
    output, weights = scaled_dot_product_attention(q, k, v)
    assert output.shape == (2, 3, 5)
    assert weights.shape == (2, 3, 3)
