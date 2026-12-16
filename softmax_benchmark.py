
import torch
import statistics

assert torch.cuda.is_available()

device = "cuda"
dtype = torch.float16

sequence_lengths = [128, 256, 512, 1024, 2048]
warmup = 50
iterations = 300
repeats = 5

def stable_softmax(x):
    maximum = torch.max(x, dim=-1, keepdim=True).values
    exp_x = torch.exp(x - maximum)
    return exp_x / torch.sum(exp_x, dim=-1, keepdim=True)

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
print("\nSOFTMAX BENCHMARK")
print("-" * 75)
print(f"{'Sequence':<12}{'Torch (ms)':<20}"
      f"{'Stable (ms)':<20}{'Torch/Stable'}")

for seq in sequence_lengths:
    x = torch.randn(
        1, 8, seq, seq,
        device=device,
        dtype=dtype
    )

    torch_time = benchmark(lambda: torch.softmax(x, dim=-1))
    stable_time = benchmark(lambda: stable_softmax(x))

    # Check numerical agreement
    reference = torch.softmax(x, dim=-1)
    result = stable_softmax(x)
    max_error = (reference - result).abs().max().item()

    ratio = torch_time / stable_time

    print(
        f"{seq:<12}{torch_time:<20.6f}"
        f"{stable_time:<20.6f}{ratio:.2f}x"
    )
    print(f"  Maximum absolute difference: {max_error:.6f}")

print("-" * 75)
print("Benchmark completed.")
