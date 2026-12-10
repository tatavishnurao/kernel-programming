# CUDA Kernels

A collection of CUDA kernels for learning and experimenting with GPU programming.

## Kernels

- Vector operations and memory copy
- Reductions
- GEMV and GEMM
- Matrix transpose
- Tensor Core GEMM
- RMSNorm
- Softmax
- SiLU and SwiGLU

## Requirements

- NVIDIA GPU
- CUDA Toolkit
- C++17-compatible compiler

Some kernels also require cuBLAS.

## Build

Compile a CUDA source file with `nvcc`:

```bash
nvcc -O3 -std=c++17 -arch=sm_89 cuda/<kernel>.cu -o <kernel>
