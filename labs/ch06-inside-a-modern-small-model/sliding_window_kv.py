"""Chapter 6: KV cache for all-global attention versus interleaved local (sliding-window) layers."""
LAYERS, KV_HEADS, HEAD_DIM, BYTES = 28, 8, 128, 2          # Qwen3-0.6B shape, bf16 cache
per_layer_token = 2 * KV_HEADS * HEAD_DIM * BYTES          # K and V


def cache_gib(context, n_global, window):
    n_local = LAYERS - n_global
    return (n_global * context + n_local * min(context, window)) * per_layer_token / 2**30


print(f"{'context':>8} {'all global':>11} {'23 local + 5 global, w=1024':>28} {'saving':>7}")
for ctx in [2048, 8192, 32768, 131072]:
    a, b = cache_gib(ctx, LAYERS, ctx), cache_gib(ctx, 5, 1024)
    print(f"{ctx:>8,} {a:>9.2f} G {b:>26.2f} G {1 - b / a:>6.0%}")
