// CUDA reference reuses the original tiled computation. The GCC worker-count
// conversion and OpenMP SIMD directive apply only to kernel.cpp.
#define TILED_GEMM_NAME "tiled_gemm_gcc"
#include "../tiled_gemm/kernel.cu"
