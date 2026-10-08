# Implementing a new benchmark kernel

## Structure and registration

- Create `kernels/<name>/` with `kernel.cpp` for OpenMP, `kernel.cu` for
  CUDA, and a `CMakeLists.txt` using `add_benchmark_kernel`.
- Register the directory in `kernels/CMakeLists.txt`.
- Implement the `Kernel` interface from `common/kernel_interface.hpp`:
  `initialize`, `run_warmup`, `run_sample`, `validate`, and `name`.
  Export `Kernel *create_kernel()`.
- Keep the kernel name consistent across source, build registration, executable
  metadata, configuration, and documentation.
- Reuse the existing runner, argument parsing, CUDA error helper, and result
  format. Avoid adding extra headers or abstractions for a simple kernel.
- A CUDA variant may reuse another kernel's implementation when the computation
  is intentionally identical. Document this clearly; do not imply that it
  implements an OpenMP-specific optimization.

## Timing and CUDA synchronization

- Measure elapsed time on the **host**, using `std::chrono` and milliseconds,
  consistent with the existing kernels. Do not replace host timing with CUDA
  event timing.
- Record allocation, host-to-device transfer, kernel execution, and
  device-to-host transfer separately in `BenchmarkResult`:
  `alloc_times`, `kernel_HtoD`, `kernel_timings`, and `kernel_DtoH`.
- After **every CUDA memory transfer**, call and check
  `cudaDeviceSynchronize()`. This includes each individual copy when a stage
  transfers multiple arrays, and applies to synchronous and asynchronous copies.
- After **every CUDA kernel launch**, check `cudaGetLastError()` and then call
  and check `cudaDeviceSynchronize()`.
- Take the host end timestamp **after** the synchronization finishes. Include
  synchronization in the measured stage so the timing covers completed work.
- Apply these completion requirements to new warmup paths as well. Warmups
  perform the same computation but do not append measured samples.
- Use `check_cuda` for CUDA calls and meaningful error messages.

Example measured kernel stage:

```cpp
start = clock::now();
my_kernel<<<blocks, threads>>>(...);
check_cuda(cudaGetLastError(), "my_kernel launch");
check_cuda(cudaDeviceSynchronize(), "my_kernel completion");
end = clock::now();
result.kernel_timings.push_back(elapsed_ms(start, end));
```

## Inputs, validation, and resource handling

- Use identical deterministic, varied inputs across backends and compiler
  versions. Preserve existing GEMM inputs when adding a GEMM variant.
- Implement correctness checking in the existing `validate()` method, outside
  measured stages. Check the full output and reject nonfinite values; use an
  appropriate tolerance for floating-point calculations and reductions.
- Validate sizes and multiplication overflow before allocating memory. Document
  whether each size parameter counts elements, bytes, or matrix dimensions.
- Check allocation and transfer failures. Release host and device allocations
  and ensure partial initialization can be cleaned up safely.
- Keep OpenMP timing boundaries equivalent to CUDA. Ensure target work completes
  before the host end timestamp; do not introduce unfinished `nowait` work.
- Report unsupported directives/compiler combinations explicitly. Do not
  silently substitute another algorithm, skip a requested compiler, or execute
  an offload benchmark on the host as a fallback.

## Configuration and workflow

- Add a sweep YAML under `configs/` using the existing schema: kernel, backends,
  compilers, architectures, parameters, blocks, threads, samples, and warmups.
- Every CUDA sweep config must explicitly select `cuda: [nvcc-13.3.73]`
  under `compilers`, including future configs. Do not use the unversioned
  `nvcc` selector or NVCC 13.2.78 unless the user changes this requirement.
- For GEMM comparisons, use matching sizes and launch settings. Preserve each
  compiler version's separate build directory and matching runtime library
  paths; avoid global library-path changes that mix compiler runtimes.
- Update README usage. Add useful authoritative technical links to the ignored
  `references.md` and distinguish documented behavior from performance guesses.
- Ask the user before significantly changing plot layouts.
- Ask before choosing performance policies such as explicit loop schedules or
  chunk sizes that the user has not requested.
- Do not add or run tests unless requested. Do not run builds or benchmarks on
  the server; provide commands for the user to execute manually on node09.
- Report what changed and which builds, tests, or measurements were actually
  performed. Do not claim a speedup without measurements.
