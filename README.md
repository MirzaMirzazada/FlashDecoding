
# FlashDecoding++: GPU Performance Experiments

Independent, component-level experiments inspired by the research paper:

**FlashDecoding++: Faster Large Language Model Inference with Asynchronization, Flat GEMM Optimization, and Heuristics**

This project investigates selected performance optimization concepts used in Large Language Model (LLM) inference, focusing on matrix multiplication, attention with KV caching, and Softmax computation.

The experiments were conducted using PyTorch on an NVIDIA RTX 3070 Laptop GPU.

> **Scope:** This project is a simplified experimental study inspired by FlashDecoding++. It is not a full reproduction of the original paper or its custom CUDA kernels.

---

## 1. Project Objectives

The main objectives are:

- Understand the computational challenges of LLM inference.
- Investigate the performance impact of GEMM padding.
- Compare full-sequence attention with one-token decoding using a KV cache.
- Compare PyTorch Softmax with a manually implemented numerically stable Softmax.
- Understand the motivation behind the optimizations proposed in FlashDecoding++.

---

## 2. Hardware Configuration

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 3070 Laptop GPU |
| GPU Memory | 8 GB |
| CPU | 11th Generation Intel Core i7 |
| System RAM | 16 GB |
| Operating System | Ubuntu 22.04 (WSL2) |

---

## 3. Software Environment

| Software | Version |
|---|---|
| Python | 3.10.12 |
| PyTorch | 2.6.0+cu124 |
| TorchVision | 0.21.0 |
| TorchAudio | 2.6.0 |
| CUDA compatibility reported by driver | 12.4 |
| Precision | FP16 |

PyTorch was installed using the CUDA 12.4 wheel distribution.

---

## 4. Project Structure

```text
FlashDecoding-Project/
│
├── gemm_benchmark.py
├── attention_kv_benchmark.py
├── softmax_benchmark.py
├── README.md
└── .gitignore
```

---

## 5. Installation and Setup

### Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install PyTorch

```bash
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

### Verify GPU availability

```python
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
```

Expected GPU:

```text
NVIDIA GeForce RTX 3070 Laptop GPU
```

---

## 6. Experiments

### Experiment 1: GEMM Padding

**Objective:** Investigate the computational overhead caused by padding small matrix dimensions.

The experiment compares:

- Direct matrix multiplication: A(M,K) × B(K,N)
- Padded matrix multiplication: A(64,K) × B(K,N)

The matrix dimensions K and N were fixed at 1024, while M varied.

Command:

```bash
python gemm_benchmark.py
```

#### Results

| M | Direct GEMM (ms) | Padded GEMM (ms) | Padded / Direct |
|---:|---:|---:|---:|
| 1 | 0.013664 | 0.029396 | 2.15x |
| 4 | 0.018995 | 0.028491 | 1.50x |
| 8 | 0.018944 | 0.021627 | 1.14x |
| 16 | 0.019193 | 0.022527 | 1.17x |
| 32 | 0.019036 | 0.021528 | 1.13x |
| 64 | 0.023996 | 0.021975 | 0.92x |

**Observation:**

Padding small matrices to M=64 generally increased execution time. At M=1, the padded operation was approximately 2.15 times slower than direct GEMM.

This experiment illustrates the motivation behind the Flat GEMM optimization proposed in FlashDecoding++.

---

### Experiment 2: Attention and KV Cache

**Objective:** Investigate the computational difference between full-sequence attention and one-token decoding using previously computed keys and values.

Two approaches were compared:

1. Full-sequence attention: computes attention outputs for all query positions.
2. Cached decoding: computes attention for only the newest query while reusing existing K and V tensors.

Configuration:

- Batch size: 1
- Attention heads: 8
- Head dimension: 64
- Precision: FP16

Command:

```bash
python attention_kv_benchmark.py
```

#### Results

| Sequence Length | Full Attention (ms) | Cached Decode (ms) | Ratio |
|---:|---:|---:|---:|
| 128 | 0.068762 | 0.070523 | 0.98x |
| 256 | 0.075981 | 0.066509 | 1.14x |
| 512 | 0.108727 | 0.068453 | 1.59x |
| 1024 | 0.391013 | 0.065751 | 5.95x |
| 2048 | 2.164961 | 0.070799 | 30.58x |

**Observation:**

At sequence length 2048, one-token cached decoding took approximately 30.58 times less time than full-sequence attention.

This illustrates why KV caching is important for autoregressive LLM inference.

**Note:** The two approaches perform different amounts of work. This is an illustrative comparison, not an isolated measurement of the speedup caused by KV caching.

---

### Experiment 3: Numerically Stable Softmax

**Objective:** Compare PyTorch's built-in Softmax implementation with a manually implemented numerically stable Softmax.

The manual implementation uses maximum subtraction:

Softmax(x_i) = exp(x_i - m) / sum(exp(x_j - m))

where m is the maximum value of the input row.

Command:

```bash
python softmax_benchmark.py
```

#### Results

| Sequence Length | PyTorch (ms) | Manual Stable (ms) | PyTorch / Manual |
|---:|---:|---:|---:|
| 128 | 0.013326 | 0.066819 | 0.20x |
| 256 | 0.010284 | 0.062573 | 0.16x |
| 512 | 0.028740 | 0.130280 | 0.22x |
| 1024 | 0.103363 | 0.472231 | 0.22x |
| 2048 | 1.058690 | 1.720214 | 0.62x |

Maximum absolute numerical differences:

| Sequence Length | Maximum Absolute Difference |
|---:|---:|
| 128 | 0.000122 |
| 256 | 0.000122 |
| 512 | 0.000122 |
| 1024 | 0.000061 |
| 2048 | 0.000031 |

**Observation:**

Both implementations produced numerically close results. However, the manual implementation was slower because it performs multiple separate GPU operations.

This experiment investigates numerical stability but does not reproduce the asynchronous Softmax kernel proposed in FlashDecoding++.

---

## 7. Comparison with the Original Paper

The following table compares the simplified experiments conducted in this project with selected findings reported in FlashDecoding++.

| Optimization / Metric | This Project | FlashDecoding++ |
|---|---|---|
| GEMM optimization | Padding M=1 to 64 was 2.15x slower than direct GEMM. | Flat GEMM achieved up to 52% speedup in its reported experiments. |
| GEMM average improvement | Not directly measured against the paper's baseline. | Reported average improvements of 7% on A100 and 17% on RTX 3090. |
| Asynchronized Softmax | Manual stable Softmax compared against PyTorch. | Up to 1.18x prefill attention speedup and 1.14x decoding attention speedup. |
| Heuristic Dataflow | Not implemented. | Up to 29% improvement over static dataflow. |
| Overall inference | No end-to-end LLM inference benchmark. | Up to 4.86x over Hugging Face on NVIDIA GPUs and 4.35x on AMD GPUs. |

**Important:** These results are not directly comparable. The paper uses specialized GPU kernels, different hardware, and different workloads. The experiments in this repository investigate selected underlying concepts rather than reproducing the paper's performance benchmarks.

---

## 8. Limitations

- Experiments use PyTorch operations rather than custom CUDA kernels.
- The original asynchronous Softmax algorithm was not implemented.
- The original Flat GEMM kernel was not reproduced.
- Heuristic Dataflow was not implemented.
- No complete LLM inference engine was benchmarked.
- Experiments were conducted on only one GPU.
- Attention comparisons involve different computational workloads.

---

## 9. Conclusion

This project investigated three important performance-related concepts in LLM inference:

1. GEMM padding overhead and its relationship to Flat GEMM optimization.
2. KV caching and the computational characteristics of autoregressive decoding.
3. Numerical stability and performance differences in Softmax implementations.

The experiments provide a practical understanding of selected optimization motivations behind FlashDecoding++.

Further work could include implementing custom CUDA kernels, investigating asynchronous execution, and evaluating end-to-end LLM inference performance.

---

## 10. Reference

Hong, K. et al. (2024).

**FlashDecoding++: Faster Large Language Model Inference with Asynchronization, Flat GEMM Optimization, and Heuristics.**

Proceedings of Machine Learning and Systems (MLSys 2024).

Paper:
https://proceedings.mlsys.org/paper_files/paper/2024/file/5321b1dabcd2be188d796c21b733e8c7-Paper-Conference.pdf

Official implementation:
https://github.com/hkeee21/FlashDecodingPlusAE

