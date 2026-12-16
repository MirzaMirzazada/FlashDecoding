
# FlashDecoding++: GPU Experiments

Independent, component-level experiments inspired by the paper:

**FlashDecoding++: Faster Large Language Model Inference with Asynchronization, Flat GEMM Optimization, and Heuristics**

## Hardware and Environment

- GPU: NVIDIA GeForce RTX 3070 Laptop GPU (8 GB)
- CPU: 11th Generation Intel Core i7
- OS: Ubuntu 22.04 (WSL2)
- Python: 3.10
- PyTorch: 2.6.0
- CUDA-enabled PyTorch: 12.4

## Experiments

### 1. GEMM Padding
Compares direct matrix multiplication with matrix multiplication padded to M=64.

### 2. Attention and KV Cache
Compares full-sequence attention with one-token decoding using cached keys and values.

### 3. Softmax
Compares PyTorch Softmax with a manually implemented numerically stable Softmax.

## Important Scope Note

These are simplified PyTorch experiments investigating concepts from FlashDecoding++.

They do not reproduce the paper's custom CUDA kernels or its complete inference implementation.

## Run the Experiments

```bash
python gemm_benchmark.py
python attention_kv_benchmark.py
python softmax_benchmark.py
```
