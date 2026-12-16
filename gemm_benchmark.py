
import torch
import statistics

assert torch.cuda.is_available()

device = "cuda"
K = 1024
N = 1024
M_values = [1, 4, 8, 16, 32, 64]

warmup = 50
iterations = 300
repeats = 5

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
print("\nREPEATED GEMM BENCHMARK")
print("-" * 65)
print(f"{'M':<10}{'Direct (ms)':<20}{'Padded (ms)':<20}{'Speedup'}")

for M in M_values:
    A = torch.randn(M, K, device=device, dtype=torch.float16)
    B = torch.randn(K, N, device=device, dtype=torch.float16)

    A_padded = torch.zeros(64, K, device=device, dtype=torch.float16)
    A_padded[:M] = A

    direct_time = benchmark(lambda: torch.matmul(A, B))
    padded_time = benchmark(lambda: torch.matmul(A_padded, B))

    speedup = padded_time / direct_time

    print(
        f"{M:<10}{direct_time:<20.6f}"
        f"{padded_time:<20.6f}{speedup:.2f}x"
    )

print("-" * 65)
print("Benchmark completed.")
