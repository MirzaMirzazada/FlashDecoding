
import torch
import statistics

assert torch.cuda.is_available()

device = "cuda"
dtype = torch.float16

# Attention dimensions
batch = 1
heads = 8
head_dim = 64

sequence_lengths = [128, 256, 512, 1024, 2048]

warmup = 20
iterations = 100
repeats = 5


def attention_without_cache(q, k, v):
    # Recalculate attention over the entire sequence
    scores = torch.matmul(q, k.transpose(-2, -1))
    scores = scores / (head_dim ** 0.5)
    weights = torch.softmax(scores, dim=-1)
    return torch.matmul(weights, v)


def attention_with_cache(q_new, k_cache, v_cache):
    # Only one new query; reuse previously computed K and V
    scores = torch.matmul(q_new, k_cache.transpose(-2, -1))
    scores = scores / (head_dim ** 0.5)
    weights = torch.softmax(scores, dim=-1)
    return torch.matmul(weights, v_cache)


def benchmark(fn):
    for _ in range(warmup):
        fn()

    timings = []

    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        for _ in range(iterations):
            fn()

        end.record()
        torch.cuda.synchronize()

        timings.append(start.elapsed_time(end) / iterations)

    return statistics.median(timings)


print("GPU:", torch.cuda.get_device_name(0))
print("\nATTENTION BENCHMARK")
print("-" * 75)
print(f"{'Sequence':<12}{'Full attention':<22}"
      f"{'Cached decode':<22}{'Speedup'}")

for seq in sequence_lengths:

    # Full-sequence attention
    q = torch.randn(
        batch, heads, seq, head_dim,
        device=device, dtype=dtype
    )
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    # Single-token query and existing KV cache
    q_new = q[:, :, -1:, :]
    k_cache = k
    v_cache = v

    full_time = benchmark(
        lambda: attention_without_cache(q, k, v)
    )

    cached_time = benchmark(
        lambda: attention_with_cache(q_new, k_cache, v_cache)
    )

    speedup = full_time / cached_time

    print(
        f"{seq:<12}{full_time:<22.6f}"
        f"{cached_time:<22.6f}{speedup:.2f}x"
    )

print("-" * 75)
print("Benchmark completed.")
