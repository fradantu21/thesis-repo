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
- Every variant of an existing kernel or mini-app must preserve the base
  implementation byte for byte wherever possible. Change only the code needed
  for the requested variant and its required names or registration. This applies
  to inputs, initialization, allocation, transfers, warmups, synchronization,
  error checks, timing boundaries, validation, and cleanup. Preserve the base's
  exact input values even when they are constant, unless the user requests
  different inputs. Do not introduce unrelated improvements, refactoring, or
  formatting changes into a variant.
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
- Every CUDA sweep config must explicitly select the server's version under
  `compilers`: `cuda: [nvcc-13.3.73]` for sm_75/sm_80 and
  `cuda: [nvcc-12.9.86]` for the L40S sm_89 server. Do not use the unversioned
  `nvcc` selector or NVCC 13.2.78 unless the user changes this requirement.
- L40S sm_89 configs use only NVCC 12.9.86 and NVHPC 26.5.0. Run them directly,
  without Slurm, with `CUDA_VISIBLE_DEVICES=1` and `OMP_DEFAULT_DEVICE=0`;
  the selected physical GPU is logical device zero inside the process.
- For GEMM comparisons, use matching sizes and launch settings. Preserve each
  compiler version's separate build directory and matching runtime library
  paths; avoid global library-path changes that mix compiler runtimes.
- Update README usage. Add useful authoritative technical links to the ignored
  `references.md` and distinguish documented behavior from performance guesses.
- Keep `README.md` focused on the current implementation, supported commands,
  configuration, and data format. Update the relevant descriptions whenever
  code or configuration changes, and remove inaccurate or obsolete text.
- Do not put implementation history, older file formats, rename or migration
  accounts, superseded code, debugging narratives, or before/after descriptions
  in the README. Describe how the project works directly, without phrasing
  such as "previously it did X, now it does Y". Technical history and experiment
  notes belong in `references.md` when useful.
- Ask the user before significantly changing plot layouts.
- Ask before choosing performance policies such as explicit loop schedules or
  chunk sizes that the user has not requested.
- Do not add or run tests unless requested. Do not run builds or benchmarks on
  the server; provide commands for the user to execute manually on node09.
- Report what changed and which builds, tests, or measurements were actually
  performed. Do not claim a speedup without measurements.

## Batched measurements

- Run measurements in batches of 20 samples by default. Preserve the requested
  total sample count and record batch identity so completed batches can be
  resumed independently with `--skip-existing`.
- For matching launch settings and kernel parameters, rotate through compilers
  after each batch, rather than collecting every batch of one compiler first.
- Plot the median of the batch medians. Summary error bars span the 25th to
  75th percentiles of those batch medians; these are not confidence intervals.
- Preserve raw timings. Do not relabel historical unbatched measurements as
  independently collected batches or pool them with the new protocol.

## Explicit asynchronous and CPU variants

- `heat_diffusion_async` is the user-requested exception to synchronization
  after every CUDA kernel launch: enqueue ordered steps on one stream, check
  launch errors, and synchronize once after the final step. Memory transfers
  retain their individual completion checks.
- Its OpenMP steps use `target nowait` with dependencies to preserve step
  order, followed by a final `taskwait` before timing ends or output is read.
- Only async variants append `enqueue_ms` to their CSVs. `allocation_ms`
  measures physical allocation; `enqueue_ms` measures host submission, and
  `kernel_ms` measures the full enqueue-to-completion interval. Enqueue and
  kernel intervals overlap and must not be added. Normal kernels keep their
  existing CSV schema. Historical async CSVs migrated from the overloaded
  allocation field use zero for unmeasured allocation; do not treat it as a
  physical allocation measurement.
- CPU OpenMP implementations live in `kernel_cpu.cpp` alongside GPU sources.
  Use distinct CPU backend/architecture metadata and actual CPU worker counts;
  do not apply the GCC GPU warp conversion or require GPU offload for CPU runs.
- `heat_diffusion_task` uses explicit dependent CPU tasks, each containing a
  synchronous GPU target step. Its CUDA reference intentionally reuses
  `heat_diffusion_async`, including that variant's synchronization exception
  and the optional `enqueue_ms` column. Keep `host_threads` distinct
  from GPU `threads` and request sufficient Slurm CPUs for the host team.
