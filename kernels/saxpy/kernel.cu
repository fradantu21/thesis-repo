#include <cstdio>
#include <cuda_runtime.h>

__global__ void add(const int *x, const int *y, int *z, int N) {
  int idX = threadIdx.x + blockIdx.x * blockDim.x;

  if (idX < N)
    z[idX] = x[idX] + y[idX];
}
