"""AI Math Kit: practical AI math equations as NumPy functions."""

from types import ModuleType

from .activations import apply_activation, gelu, relu, sigmoid, softmax, tanh_activation
from .attention import (
    apply_attention_mask,
    attention_output,
    attention_scores,
    attention_weights,
    causal_mask,
    feed_forward_network,
    key_projection,
    multi_head_attention_split,
    multi_head_concat,
    next_token_probability,
    pre_norm_attention_block,
    query_projection,
    scaled_attention_scores,
    scaled_dot_product_attention,
    value_projection,
)
from .decoding import greedy_decode, renormalize_probs, repetition_penalty, temperature_scale_logits, top_k_filter, top_p_filter
from .design import attention_params, linear_layer_params, mlp_params, transformer_block_params, transformer_params
from .embeddings import (
    add_positional_embeddings,
    cosine_similarity,
    dot_similarity,
    embedding_lookup,
    euclidean_distance,
    normalize_vector,
    retrieval_score,
    squared_distance,
    top_k_retrieval,
    vector_norm,
)
from .hardware import (
    activation_memory,
    arithmetic_intensity,
    cache_hit_rate,
    cache_miss_rate,
    kv_cache_size,
    latency_per_token,
    matmul_flops,
    memory_bandwidth_time,
    parameter_memory,
    tokens_per_dollar,
    tokens_per_second,
    training_compute_estimate,
    utilization,
)
from .layers import linear_layer, logits_from_hidden, matrix_multiply_layer, residual_add, weighted_sum
from .losses import cross_entropy, language_model_loss, mean_absolute_error, mean_squared_error, mini_batch_loss, scale_loss
from .metrics import (
    accuracy,
    average_log_probability,
    effective_batch_size,
    error_rate,
    f1_score,
    perplexity,
    precision,
    recall,
    sequence_log_probability,
    steps_per_epoch,
    tokens_per_batch,
    total_tokens,
)
from .normalization import batch_norm, feature_mean, feature_variance, layer_norm
from .optimizers import (
    accumulate_gradients,
    adam_first_moment,
    adam_second_moment,
    adam_update,
    apply_dropout,
    average_accumulated_gradient,
    average_gradient,
    bias_update,
    cast_precision,
    clip_gradient,
    cosine_lr_decay,
    dropout_mask,
    exponential_moving_average,
    gradient_descent_update,
    l1_regularization_loss,
    l2_regularization_loss,
    learning_rate_warmup,
    linear_lr_decay,
    momentum_update,
    parameter_average,
    running_average_loss,
    scaled_dropout,
    unscale_gradient,
    weight_decay,
    weight_update,
)
from .quantization import (
    apply_sparsity_mask,
    compression_ratio,
    dequantize_affine,
    int8_dot_product,
    lora_update,
    low_rank_factorization_reconstruct,
    prune_small_weights,
    quantization_scale,
    quantize_affine,
    quantize_symmetric,
)
from .reinforcement import advantage, discounted_return, policy_loss, policy_probability, q_update, reward_sum, value_update
from .utils import bytes_to_gb, bytes_to_kb, bytes_to_mb, ensure_numpy, safe_divide
from .vision import avg_pool2d, conv2d_multi_channel, conv2d_single_channel, image_patch_embedding, max_pool2d, pixel_normalize

__all__ = [name for name, value in globals().items() if not name.startswith("_") and not isinstance(value, ModuleType) and name != "ModuleType"]
