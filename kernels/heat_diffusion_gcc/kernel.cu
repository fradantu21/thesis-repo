// CUDA reference uses the same heat evolution as heat_diffusion.
// The SIMD directive is specific to the OpenMP implementation.
#define HEAT_DIFFUSION_NAME "heat_diffusion_gcc"
#include "../heat_diffusion/kernel.cu"
