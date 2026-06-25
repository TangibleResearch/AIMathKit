from aimathkit import dequantize_affine, quantize_affine, quantize_symmetric


def test_quantize_dequantize_does_not_crash():
    q = quantize_affine([0.0, 0.5, 1.0], scale=0.1, zero_point=0)
    x = dequantize_affine(q, scale=0.1, zero_point=0)
    qs = quantize_symmetric([-1.0, 0.0, 1.0])
    assert q.shape == x.shape
    assert qs.shape == (3,)
