from aimathkit import bytes_to_mb, kv_cache_size, relu, softmax, top_k_retrieval


def main() -> None:
    print("ReLU:", relu([-2, -1, 0, 1, 2]))
    print("Softmax:", softmax([2.0, 1.0, 0.1]))

    cache = kv_cache_size(
        batch=1,
        seq_len=2048,
        layers=24,
        heads=16,
        head_dim=64,
        bytes_per_value=2,
    )
    print("KV cache MB:", bytes_to_mb(cache))

    indices, scores = top_k_retrieval([1.0, 0.0], [[0.2, 0.1], [1.0, 0.2], [0.4, 0.9]], k=2)
    print("Top docs:", indices, scores)


if __name__ == "__main__":
    main()
