from aimathkit import kv_cache_size, parameter_memory


def test_kv_cache_size_expected_integer():
    assert kv_cache_size(batch=1, seq_len=2, layers=3, heads=4, head_dim=5, bytes_per_value=2) == 480


def test_parameter_memory():
    assert parameter_memory(1000, 2) == 2000
