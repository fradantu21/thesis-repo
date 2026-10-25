# CUDA and OpenMP Kernel Benchmarks

This project builds the same kernel interface for CUDA and OpenMP NVIDIA GPU
offload, then runs compiler-aware experiments from Python. Each benchmark
configuration produces one CSV file.

Each configure preset exposes its complete compiler/linker flag list through
the `BENCH_FLAGS` environment variable.

Flags use CMake's semicolon-separated list syntax. To add a flag, append it to
`BENCH_FLAGS` in the relevant preset, for example:

```json
"BENCH_FLAGS": "-O3;-DNDEBUG;-Wall"
```

The same list is passed during compilation and linking.

The implemented kernels are `vector_add`, `transfer_kernel`, `transfer_kernel_nvhcp`, `transfer_kernel_pinned`, `naive_gemm`,
`gemm_simd`, `loop_gemm`, `tiled_gemm`, `tiled_gemm_shared`,
`tiled_gemm_gcc`, `heat_diffusion_double`,
`heat_diffusion_float`, `heat_diffusion_async`, `heat_diffusion_task`, `heat_diffusion_gcc`,
and `vector_add_gcc`.
`transfer_kernel` measures one device allocation and one transfer in each
direction without launching computation; its `kernel_ms` value is always zero.

`naive_gemm` uses three explicit loops in `i`, `j`, `k` order in both OpenMP
and CUDA. Each output element uses a local `float` accumulator over k and is
written once, so C needs no zero initialization. OpenMP uses `collapse(2)` to
parallelize the i and j loops. CUDA distributes rows across blocks and columns
across threads, with strides to cover arbitrary matrix sizes. A, B, and C are
allocated per warmup/sample; all three allocations count toward `allocation_ms`.
The CUDA references for `gemm_simd` and `loop_gemm` include this implementation
and inherit the change. Existing CSVs are not regenerated; use a separate
results root for new runs to avoid mixing code versions or skipping them with
`--skip-existing`.

`gemm_simd` preserves its flattened output loop: `index` identifies one
output, with row `index / N` and column `index % N`. OpenMP applies
`target teams distribute parallel for simd` to that loop, without `collapse`.
Each output uses a scalar accumulator over the sequential `k` loop.
`loop_gemm` uses the same flattened output loop with `target teams loop`,
also without `collapse`.
Both warmups use the same computation as measured samples. Recollect
measurements after rebuilding if existing data came from a different version.

## A30 build (`sm_80`)

Configure only presets for compilers installed with NVIDIA offload support:

```bash
cmake --preset cuda-sm80
cmake --build --preset cuda-sm80

cmake --preset openmp-clang-sm80
cmake --build --preset openmp-clang-sm80

cmake --preset openmp-clang22-sm80
cmake --build --preset openmp-clang22-sm80

cmake --preset openmp-gcc-sm80
cmake --build --preset openmp-gcc-sm80

cmake --preset openmp-gcc14-sm80
cmake --build --preset openmp-gcc14-sm80

cmake --preset openmp-gcc16-sm80
cmake --build --preset openmp-gcc16-sm80

cmake --preset openmp-nvhpc-sm80
cmake --build --preset openmp-nvhpc-sm80
```

The GCC 14 and GCC 16 presets use separate build directories and explicit
compiler paths, so both builds can remain configured at the same time.

Build all sm80 compiler variants with `./build_sm80.sh`. The script configures
and builds CUDA using the incoming environment before sourcing `setup_env.sh`.
It resolves `nvcc` to an explicit path and retries CUDA configuration once if
the first attempt fails, restoring preset settings after a compiler cache reset.
It then loads `setup_env.sh` and builds GCC 14/16, Clang 14/22, and NVHPC,
and prints all CMake/compiler output. It builds registered benchmark targets
individually and continues after a failed kernel. The final report lists only
failures, identifying the preset and exact kernel target (or configure stage),
and exits nonzero if any build/configuration failed. Successful targets are not
listed in a final summary. Unavailable targets remain reported by CMake warnings.
The default is four parallel build jobs; use `BUILD_JOBS=8 ./build_sm80.sh`
to change it. Unsupported `loop_gemm` targets remain explicitly reported by
the CMake support warnings. The script does not run benchmarks or tests.

The `cuda-sm80` preset pins both the C++ compiler and NVCC's host compiler
to `/usr/local/gcc-14.2.1/bin/g++`. This prevents the GCC 16 entry in `PATH`
from being selected by a CUDA toolkit that does not support it. CUDA executables
also embed the selected GNU C++ compiler's runtime library directories.

The A30 Clang preset uses `clang++-14` and explicit NVPTX OpenMP offload flags.
The compiler must have its matching `libomp` and `libomptarget` runtime installed.

The `openmp-clang22-sm80` preset uses `~/llvm-project/build/bin/clang++`
and a separate `build/openmp-clang22-sm80` directory. Its explicit library
search paths and embedded DT_RPATH point to `~/llvm-project/build/lib` and
`~/llvm-project/build/lib/x86_64-unknown-linux-gnu`, plus
`~/llvm-project/build/runtimes/runtimes-bins/openmp/runtime/src` for `libomp.so`,
keeping the local LLVM
OpenMP libraries with these executables. No global `LD_LIBRARY_PATH` is needed.
The home directory is expanded using `$penv{HOME}` in the preset. Executable
names and benchmark metadata use the compiler's detected version.

If a compiler is not on `PATH`, override it at configuration time, for example:

```bash
cmake --preset openmp-clang-sm80 -DCMAKE_CXX_COMPILER=/path/to/clang++
```

## Run benchmarks

### Queue configs on node09

Use the existing executables and submit one Slurm job per A30 config from the
cluster login node:

```bash
cd ~/personal/thesis-environment
./submit_node09.sh
```

By default this selects `configs/*_a30.yaml` in filename order. To choose
configs and their execution order explicitly:

```bash
./submit_node09.sh configs/gemm_simd_a30.yaml configs/loop_gemm_a30.yaml
```

Each job requests partition `gpu-excl`, node `node09`, and exclusive node use.
Jobs are chained with `afterany`: the next config is released when the previous
job finally ends, including failure or cancellation. Submission returns immediately;
there is no interactive `salloc` session and no build step. Each job loads
`setup_env.sh` and runs `srun python3 -u -m bench sweep --skip-existing` for its
config. `--skip-existing` is used on the first run and every restart. Missing
executables fail explicitly. CSVs are published through an atomic rename, so
an interrupted write does not publish an incomplete final CSV.

Slurm sends the batch shell `USR1` about 60 seconds before the allocation's
deadline. The shell calls `scontrol requeue` to return the same job to the
queue, retaining its dependencies. On restart, completed CSVs are skipped;
the interrupted batch starts again; completed batches remain available. Stdout/stderr logs append across
restarts and identify the restart count. This requires the cluster to permit
job-owner requeueing; rejection is reported explicitly. Normal benchmark
failures are not retried automatically. A single batch, including startup, warmups, validation and cleanup, must fit
within one allocation's usable time. A sample interrupted inside a batch is
not checkpointed. Smaller batches improve restart granularity; they do not
change Slurm's partition limits or requeue permissions.

No time or memory requests are specified. Slurm's partition defaults and
administrative limits still apply; queueing separately does not make an
individual config unlimited. Check the partition settings with
`scontrol show partition gpu-excl`.

Logs are stored separately for each config/job under `results/slurm/` and are
included by `./fetch_results`. Inspect queued jobs with:

```bash
squeue -u "$USER"
```

### Kernel variants

`vector_add_gcc` computes `c[i] = a[i] + b[i]` with
`target teams distribute parallel for simd`. The OpenMP target is restricted
to GCC; other compiler builds report it as unavailable. Initialization probes
for GPU execution and rejects host fallback. It uses the existing four host
timing stages, allocation/transfer error checks, and complete output validation.
`size` counts float elements, with overflow checked before allocation.

The new variant uses deterministic varied inputs with exactly representable
FP32 sums: `a[i]=((i%257)-128)/16` and `b[i]=((i%31)-15)/8`, with signed
subtraction. Validation compares every result against a double-precision sum
and rejects nonfinite values. Its CUDA reference performs the same addition
on identical inputs, with synchronization after each launch and individual
transfer, including warmups; it does not implement an OpenMP SIMD optimization.
The original `vector_add` retains its constant inputs of 1 and 2, so a
comparison also changes input values as well as the directive/worker settings.
No speedup is claimed.

The GCC 14/16 config uses the baseline sizes, 56/128 blocks, 100 samples, and
10 warmups. Its thread counts are four/eight OpenMP workers, corresponding
to 128/32 and 256/32 hardware threads under GCC's warp mapping. The kernel
receives these counts directly and does not divide again. No explicit schedule
or SIMD width is added.

Build and run on node09:

```bash
cmake --preset openmp-gcc14-sm80
cmake --build --preset openmp-gcc14-sm80 --target vector_add_gcc_openmp --parallel 4
cmake --preset openmp-gcc16-sm80
cmake --build --preset openmp-gcc16-sm80 --target vector_add_gcc_openmp --parallel 4
python3 -m bench sweep --config configs/vector_add_gcc_a30.yaml --skip-existing
```

`heat_diffusion_double` implements the fixed-step heat evolution selected from the
[ENCCS mini-app](https://enccs.github.io/openmp-gpu/miniapp/), using FP64,
two device-resident fields, a five-point stencil, and fixed boundary cells.
The paper's Laplace application instead uses Jacobi iteration to find a steady
state with convergence reductions; this kernel does not reproduce that case.
At equilibrium, the heat equation reduces to the Laplace equation.

`--size N` is the interior dimension of a square grid; storage is `(N+2)^2`
values per field (8 bytes each for FP64, 4 bytes for FP32). `--steps K` is a
positive number of time steps (default 1000). Initial interior temperatures are 5 in a centered disk of radius `N/6`
and 65 elsewhere. The top, bottom, left, and right halo temperatures are 85,
5, 70, and 20; top/bottom values take precedence at corners. These assignments
define this project's ENCCS-inspired input, not a claimed exact copy of its
source initialization. Diffusivity is 0.5, grid spacing is 0.01 in both
directions, and the time step is the stability limit
`dx²*dy² / (2*alpha*(dx²+dy²))`.

Every sample allocates two fields, initializes both on the device, performs
the complete `steps` loop, and copies back the final field. `kernel_ms` measures
the whole evolution; it is not the duration of a single step. Host-to-device
time covers two field copies; device-to-host time covers one.

Both backends use host-controlled time-step loops with fields kept on the GPU,
following the ENCCS execution pattern. CUDA launches one stencil kernel per
step, checks the launch, synchronizes its completion, and swaps host pointer
roles. Every individual transfer is also synchronized, including warmups.
OpenMP uses synchronous `target teams distribute parallel for collapse(2)`
regions, with no explicit schedule or SIMD policy. An initialization probe
rejects host fallback. `kernel_ms` includes the complete step loop, launches,
completion waits, and host pointer swaps. No full-grid transfer occurs between
steps. The temporary cooperative CUDA implementation has been removed; no
cooperative-launch support or resident-grid restriction is required.

`validate()` evolves an independent CPU reference for the same number of steps
and checks every final value. Boundary values must match exactly; interior
values use tolerance `1e-9 * max(1, abs(expected))`, with nonfinite results
rejected. CPU validation is outside measured stages and can take substantial
time for large grids and many steps. No plotting, image output, convergence
test, or max/add reduction is part of this mini-app.

After syncing, build on node09 and run:

```bash
./build_sm80.sh
python3 -m bench sweep --config configs/heat_diffusion_double_a30.yaml --skip-existing
```

`heat_diffusion_float` uses the same stencil, initialization, launch settings,
and host timing with FP32 fields and FP32 stencil coefficients/arithmetic.
The disk geometry is computed identically for both precisions, so every grid
starts with the same temperatures. Its independent CPU reference still uses
FP64. FP32 interior results use tolerance `1e-4 * max(1, abs(expected))`;
FP64 retains `1e-9`. Both reject nonfinite values and require exact boundaries.
These are numerical validation tolerances, not bitwise equality guarantees.

The FP32 and FP64 A30 sweeps use four sizes, 1000 steps, 128 blocks,
128/256 threads, and 100 measured executions split into five batches of 20.
Each batch starts a new executable and performs one warmup. These are project
sweep choices, not the paper's experimental parameters. For queued execution:

```bash
./submit_node09.sh configs/heat_diffusion_double_a30.yaml configs/heat_diffusion_float_a30.yaml
```

The original `heat_diffusion` sources/config are now named
`heat_diffusion_double`. Existing raw CSVs were moved to that directory and
their benchmark column renamed without changing measurements. They remain
historical single-run measurements; they are not five-batch measurements.
Existing plots and Slurm logs under the old name are preserved as historical
artifacts, including the original plot titles. Regenerate plots from the raw
CSVs to obtain current labels. No existing data is relabeled as FP32.

`heat_diffusion_gcc` distributes rows between OpenMP teams/workers and applies
SIMD to the inner column loop:

```cpp
#pragma omp target teams distribute parallel for ...
for (std::size_t row = 1; row <= N; ++row) {
  #pragma omp simd
  for (std::size_t column = 1; column <= N; ++column) {
    // Update one cell from the previous field.
  }
}
```

This exposes neighboring columns to SIMD within each time step, with no
`collapse` clause. The
host-controlled step loop, FP64 arithmetic, initial/boundary temperatures,
device-resident grids, validation, and timing remain those of `heat_diffusion_double`.
`kernel_ms` still records the total time for all steps. The requested thread
count is passed directly to OpenMP. The GCC 14/16 config requests four and eight
workers, representing 128/32 and 256/32 hardware threads under GCC's warp
mapping; the kernel does not divide these values again. No explicit schedule
or SIMD width is added. The OpenMP target is restricted to GCC,
with explicit build warnings for other compilers. Its optional CUDA reference
includes the base CUDA implementation under the new benchmark name; CUDA does
not implement the OpenMP-specific SIMD directive. No speedup is established.

Build and benchmark on node09:

```bash
cmake --preset openmp-gcc14-sm80
cmake --build --preset openmp-gcc14-sm80 --target heat_diffusion_gcc_openmp --parallel 4
cmake --preset openmp-gcc16-sm80
cmake --build --preset openmp-gcc16-sm80 --target heat_diffusion_gcc_openmp --parallel 4
python3 -m bench sweep --config configs/heat_diffusion_gcc_a30.yaml --skip-existing
```

Compare with the baseline:

```bash
python3 -m plotting compare-kernels \
  --kernel heat_diffusion_double heat_diffusion_gcc --compiler-tag gcc-14.2.1 --q1q3
```

`tiled_gemm_shared` preserves the earlier team-shared-array implementation as
a separate benchmark. It uses the same 16×16 tiled computation, boundaries,
inputs, validation, and host timing as `tiled_gemm`, but OpenMP declares its
tile buffers inside each team and shares them with parallel threads using
`shared(...)`. It does not use allocators or require `dynamic_allocators`.
Its OpenMP buffers' physical GPU memory placement is compiler dependent.
CUDA reuses the same explicit shared-memory tiled implementation under the
new benchmark name. The sweep requests GCC 16, Clang 14/22, NVHPC, and NVCC
with the same sizes and launch settings as the allocator variant.

After rebuilding:

```bash
python3 -m bench sweep --config configs/tiled_gemm_shared_a30.yaml
python3 -m plotting compare-kernels \
  --kernel tiled_gemm_shared tiled_gemm --q1q3
```

`tiled_gemm` mirrors a cooperative 16×16 tiled matrix multiplication in CUDA
and OpenMP. Each block/team loads A and B tiles, synchronizes, computes its
output elements, and synchronizes before reusing the buffers. Both versions
use the same element ownership, ascending inner-index order, zero padding for
matrix edges, and block/team-strided output tile assignment. With 128 threads,
each thread owns two tile elements; with 256 threads, each owns one, provided
the OpenMP runtime supplies the requested thread count. OpenMP indexing uses
actual team/thread counts when the runtime supplies fewer.

CUDA explicitly uses three 256-float shared-memory arrays (3 KiB per block).
OpenMP now explicitly allocates the same three buffers from
`omp_low_lat_mem_space`, using `access=cgroup` and `fallback=null_fb` traits.
One thread allocates 3 KiB per team, an implicit barrier publishes the pointer,
and the team frees it after computation. Allocator creation or allocation failure
stops the benchmark; no default-memory allocation is substituted. This requires
`omp requires dynamic_allocators` and device-side allocator API support.
GCC NVPTX documents this low-latency pool as GPU shared memory with the cgroup
access trait. Its default pool is 8 KiB per team. Other compiler runtimes'
implementation of the requested memory space has not been verified; compile
acceptance alone does not prove physical memory placement. Unsupported allocator
directives fail the build instead of being ignored. GCC also maps OpenMP parallel threads
differently from CUDA threads, so matching algorithms and requested counts do
not guarantee identical physical GPU execution. No speedup has been measured.
An OpenMP host fallback is rejected explicitly. Device-side allocator setup and
cleanup are included in host kernel timing; CUDA reserves its buffers statically.

The kernel preserves naive GEMM's deterministic inputs, full-output validation,
and host timing. CUDA synchronizes after each transfer and launch, in warmup
and measured runs. The configuration requests NVCC, GCC 16, and Clang 22
for sizes 256/512/1024/2048, 128 blocks, 128/256 threads, 100 samples,
and 10 warmups.
NVHPC 26.5 reported that `requires dynamic_allocators` is unsupported. Its
`tiled_gemm` target is explicitly reported as unavailable during configuration,
and NVHPC is excluded from this sweep; other kernels remain available.
The reported GCC 14 strict teams-nesting error was corrected by moving device
checks inside the parallel region. Mutable allocator traits accommodate both
Clang headers. GCC 16 linked the allocator version in the supplied build log;
runtime allocator behavior and correctness remain untested.

After rebuilding on node09:

```bash
python3 -m bench sweep --config configs/tiled_gemm_a30.yaml
```

Compare the collected data with:

```bash
python3 -m plotting compare-kernels \
  --kernel naive_gemm gemm_simd tiled_gemm --q1q3
```

### GCC-specific tiled GEMM

`tiled_gemm_gcc` retains the 16×16 tiles, three team-accessible buffers,
low-latency allocator with null fallback, and barriers of `tiled_gemm`.
For GCC NVPTX, the requested `--threads` count is divided by 32 before
`thread_limit` and `num_threads`: 128 requests four OpenMP workers and 256
requests eight. The CSV retains the original requested count. Counts below 32
or not divisible by 32 are rejected. `size` is the square matrix dimension.

The 256 elements of each tile are split into eight contiguous groups of 32.
Worker `tid` owns groups `tid`, `tid + actual_worker_count`, and so on, with
`omp simd` over the 32 neighboring elements in each group. Four workers own two
groups each; eight workers own one each. Initialization, input loading,
computation, and output storage all use this ownership and SIMD structure.
The inner 16-term dot product stays sequential. No explicit OpenMP schedule or
`simdlen` is added. Inputs, full-output validation, barriers, and host timing
remain the same as `tiled_gemm`.

This tests whether contiguous SIMD access reduces the shared-memory conflicts
observed in the earlier worker-stride version. Memory-barrier stalls and local
memory traffic also require profiling; this change is not a proven fix for them.
The ignored `references.md` records the motivation and complete before/after
tile-phase code. Existing CSVs describe the earlier implementation; preserve
them by collecting this experiment in a separate results root:

```bash
python3 -m bench --results-root results/raw-contiguous \
  sweep --config configs/tiled_gemm_gcc_a30.yaml
```

The OpenMP target is built only with GCC; other compilers receive an explicit
configuration warning. The CUDA reference reuses the original tiled CUDA
implementation and does not apply the GCC worker conversion. The sweep below
requests only GCC 14 and GCC 16, using their existing separate build directories
and runtime library paths. No performance improvement is established yet.

Build and run on node09:

```bash
cmake --preset openmp-gcc14-sm80
cmake --build --preset openmp-gcc14-sm80 --target tiled_gemm_gcc_openmp --parallel 4
cmake --preset openmp-gcc16-sm80
cmake --build --preset openmp-gcc16-sm80 --target tiled_gemm_gcc_openmp --parallel 4
python3 -m bench sweep --config configs/tiled_gemm_gcc_a30.yaml --skip-existing
```

```bash
python3 -m plotting compare-kernels \
  --kernel tiled_gemm tiled_gemm_gcc --compiler-tag gcc-14.2.1 --q1q3
```

`loop_gemm` uses `target teams loop` for the outer output-element loop in
warmup and measured runs, with the same inputs, validation, and timing boundaries
as naive GEMM. Its CUDA implementation reuses the naive GEMM source.

```bash
python3 -m bench sweep --config configs/loop_gemm_a30.yaml --skip-existing
```

This config requests NVCC, GCC 14.2.1 and 16.2.0, Clang 14.0.0 and 22.1.8,
and NVHPC, using sizes 256/512/1024/2048, 128 blocks, 128/256 threads,
100 samples, and 10 warmups. Reconfigure and build the corresponding presets
before running the sweep.

OpenMP builds probe `target teams loop` with warnings treated as errors.
An unsuccessful probe produces an explicit CMake warning identifying the
compiler and log location, and does not build that compiler's `loop_gemm` target.
Other kernels can still build. A sweep requesting an unavailable target stops
with a missing-executable error; it does not silently skip that compiler.
There is no fallback to a different OpenMP directive. The probe confirms
compile/link acceptance, not a particular GPU scheduling strategy.

`gemm_simd` adds `simd` to the OpenMP outer output-element loop in both
warmup and measured runs. It retains the naive GEMM inputs, validation, and
timing boundaries. Its CUDA implementation reuses the naive GEMM source.
Run `python3 -m bench sweep --config configs/gemm_simd_a30.yaml` to compare
GCC 16.2.0, Clang 22.1.8, NVHPC (`nvc++`), and NVCC with 128 blocks and
128/256 threads on sizes 256, 512, 1024, and 2048.

Run directly from the source tree:

```bash
python3 -m bench list

python3 -m bench run \
  --kernel vector_add \
  --backend openmp \
  --compiler clang \
  --architecture sm_75 \
  --blocks 128 \
  --threads 256 \
  --samples 1000 \
  --warmups 10 \
  --size 1048576
```

Kernel-specific options can use either `--key value` or `--param key=value`.
The launcher rejects ambiguous executable selections.

Executable discovery prints a warning with the executable path and error if
`--describe` fails, including missing-library errors from the runtime loader.

The Python launcher runs every OpenMP executable with
`OMP_TARGET_OFFLOAD=MANDATORY`. If target offload is unavailable, the OpenMP
runtime terminates the benchmark, Python reports the failure, and no result CSV
is written. Set the same environment variable when invoking an OpenMP
executable directly.

Run a matrix from YAML:

```bash
python3 -m bench sweep --config configs/vector_add_a30.yaml

python3 -m bench sweep --config configs/transfer_kernel_a30.yaml

python3 -m bench sweep \
  --config configs/naive_gemm_gcc_56x64_a30.yaml \
  --skip-existing
```

Use `--skip-existing` to resume only missing or invalid batches:

```bash
python3 -m bench sweep \
  --config configs/gemm_simd_a30.yaml \
  --skip-existing
```

The check uses the exact result path, including architecture, kernel, backend,
compiler version, kernel parameters, blocks, threads, samples, and warmups.
It also includes batch index and batch size. Existing batch CSV contents are
validated for row count, sample indices, identity, correctness and finite timings.
Skipped batches print `Skipping existing batch: <path>`. Historical CSVs without
batch metadata do not satisfy this check and remain separate from new results.
To use another destination, pass `--results-root /path/to/results` before `sweep`.

Install the optional command name in a virtual environment with:

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/kernel-bench list
```

## Batched execution and compiler rotation

All shipped sweep configs explicitly request `samples: 100` and
`batch_size: 20`, giving five batches per compiler and configuration. General
kernel configs select NVCC 13.3.73, GCC 14.2.1/16.2.0, Clang 14.0.0/22.1.8,
and NVHPC 26.5.0. `tiled_gemm` excludes NVHPC and `loop_gemm` excludes Clang 14.
The three kernels restricted to GCC in CMake (`tiled_gemm_gcc`,
`heat_diffusion_gcc`, and `vector_add_gcc`) retain GCC 14/16 configs.
Local configs retain architecture `sm_75`; their selected compiler versions
require matching builds for that architecture. Config filenames are preserved,
including older names referring to individual compiler families.

`samples` remains the total number of measured samples per compiler and
configuration. `batch_size` defaults to 20; set it in YAML or override it with
`python3 -m bench sweep --config CONFIG --batch-size 20 --skip-existing`.
`bench run` also accepts `--batch-size`. For example:

```yaml
samples: 100
batch_size: 20
warmups: 10
```

This launches five separate processes per compiler, each with 20 measured
samples and its own 10 warmups. For each size/blocks/threads configuration,
the sweep runs batch 1 with compiler A, then B, then C (including CUDA),
then batch 2 with A, B, C, and so on, in the config's backend/compiler order.
On resume, completed batches are skipped in that rotation. Each invocation is
announced before launch and its published file is printed immediately afterward.
A total below 20 produces one shorter batch; a nonmultiple of 20 ends with a
shorter batch. Every batch median has equal weight, including a shorter last
batch; use totals divisible by the batch size for equally sized batches.

For each timing metric, the new summary bar is the median of the batch medians:
`median(median(batch_1), ..., median(batch_5))`. Error bars span the 25th to
75th percentiles of those batch medians (linear interpolation). They describe
variation between batches, not confidence intervals. One batch gives a zero
width interval and cannot measure variation between batches. All raw samples
are retained in their batch files. Each executable still receives an ordinary
`--samples 20`; no C++ runner or timing changes are needed.

Plot commands automatically use this statistic for batch data, including
compiler-version and kernel comparisons. Older `--stat`, `--q1q3` and
`--trim-percent` settings apply only to legacy CSVs; a notice explains this
when batch data is selected. Legacy single-run CSVs are plotted separately and
are never retroactively split into batches. Select new data with
`--batch-size 20`, or legacy data with `--batch-size 0`. Summary output names
include the protocol and batch size to prevent overwriting legacy plots.
`stddev` remains a legacy raw-run command; use `summary` for batch data.

A summary requires all batches of each selected run; it reports incomplete
series and asks you to resume rather than presenting a partial estimate as the
final result. Traces can show incomplete runs, label their completed batch
count, and offset sample indices by batch position. Changing batch size starts
a different result series. When benchmark code changes, use a fresh results
root or remove its previous batch files; `--skip-existing` cannot detect source
changes.

## Results

Each completed batch is stored as one CSV under:

```text
results/raw/<architecture>/<kernel>/<backend>-<compiler>/
  <kernel-parameters>_bN_tN_sN_wN_batch-I_batchsize-B.csv
```

All four timing columns use fixed-point notation with exactly six decimal
places, including trailing zeros (for example, `2.500000` and `0.000000`).
Timings are in milliseconds; the sample index is an integer.

The compact filename controls are `b` for blocks/teams, `t` for threads, `s`
for samples, and `w` for warmups. For example:

```text
results/raw/sm80/naive_gemm/openmp-clang-14.0.0/
  size-256_b128_t256_s100_w10_batch-0_batchsize-20.csv
```

`--blocks` controls CUDA launch blocks and OpenMP `num_teams`. It defaults to
128. CUDA kernels use a grid-stride loop so every input element is processed.

`kernel_ms` uses host elapsed time around synchronous kernel execution for both
backends. This is because openmp doesn't have a direct way to measure
execution time directly on the device.

Both GEMM variants use the same fixed, varied input patterns for CUDA and
OpenMP. Their existing `validate()` functions check every final output against
a reference value with floating-point tolerance, outside the timed sections.
Rebuild the executables to use these inputs; existing CSVs keep their old data.

With `--warmups 0`, no preliminary OpenMP target region or data transfer
executes before sample zero.

Running the same configuration again replaces its batch CSVs unless the sweep
uses `--skip-existing`. Failed batches print an error and publish no final CSV.
Completed batches from earlier invocations are retained.

## Plot results

Summary and trace legends include the compiler version, for example
`OpenMP GCC 16.2.0`. Summary figures show the compiler/color legend once at
the top. Below each subplot, colored dots identify the corresponding timing
values in milliseconds. Kernel and compiler-version comparisons use the same
arrangement, with their compared series in the shared legend.

The `--input` directory is the raw-results root (`results/raw` by default).
Plotting reads the architecture-first layout documented above, including compact
`_bN_tN_sN_wN.csv` filenames. Multiple kernel parameters are joined with `+`,
for example `cols-512+rows-256_b128_t256_s100_w10.csv`.

Old-layout CSVs under `<kernel>/<backend>/<compiler>/<architecture>/` are
skipped with one warning reporting their count and an example path. They are
not loaded or migrated. If only old-layout files are present, plotting reports
that no supported result files were found. Invalid paths, filenames, or CSV
contents outside that recognized legacy layout still produce errors.

Create separate average comparison PNGs for all four raw timing columns:

```bash
python3 -m plotting summary \
  --input results/raw \
  --output results/plots \
  --trim-percent 5 \
  --stat mean
```

or just:

```bash
python3 -m plotting summary
```

to get the mean of the central Q1-Q3 interval use:

```bash
python3 -m plotting summary --q1q3
```

The command writes one plot each for `htod_ms`, `allocation_ms`, `dtoh_ms`, and
`kernel_ms` for every kernel found below the input directory. Kernels are never
combined: their names are included in plot titles and output directories. Pass
`--kernel` or `--metric` one or more times to plot only selected values.

Each logical plot configuration has one directory containing its metric files:

Summary figures use columns for input sizes (or the selected x-axis parameter)
and rows for thread counts. Each size is labeled once at the top, and each
thread count once on the left. Each size column has its own y-axis scale, shared
across its thread rows. Axes start at zero and show actual milliseconds; compare
the labeled values rather than bar heights across different size columns.
Missing size/thread combinations are labeled `No data`.

```text
results/plots/<architecture>/<kernel>/<plot-type-and-configuration>/
  allocation_ms.png
  dtoh_ms.png
  htod_ms.png
  kernel_ms.png
```

Summary directory names begin with `summary-raw-mean`, `summary-q1q3-mean`, or
`summary-trimN-mean` and include compiler tags, x-axis values, and compact
`b`/`t`/`s`/`w` controls. The statistic changes to `median` when requested.
Recording the exact compiler set prevents filtered plots from overwriting
unfiltered comparisons. Compiler names already identify the backend, so these
directory names omit `cuda` and `openmp`.

The x-axis defaults to `size`, or to the kernel's only filename parameter. Use
`--x-parameter NAME` when a kernel has multiple parameters. Any other varying
parameters must be selected with `--param NAME=VALUE` so configurations are not
silently combined.

To plot standard deviation over all recorded samples using the same summary grid:

```bash
python3 -m plotting stddev --kernel naive_gemm --metric kernel_ms
```

The command accepts the summary data filters and output options. It calculates
population standard deviation, `sqrt(sum((x - mean(x))**2) / N)`, separately
for each run, including all outliers. Values are in ms; a one-sample run has
zero standard deviation.
Rows represent thread counts and columns represent sizes, with the same colors
and independent column scales as summary. Trimming and Q1-Q3 filtering are not
available. Output directories start with `stddev-raw-stddev`.
If multiple versions of a compiler are present, select one with
`--compiler-tag` as for summary to avoid combining separate runs.

Plots are also separated by architecture, blocks, requested samples, and
warmups. These values appear in each title and configuration directory. This
prevents results from incompatible run configurations from being pooled into
one bar. Use
`--architecture`, `--blocks`, `--samples`, or `--warmups` to select specific
configurations.

### Compare compiler versions

Compare two or more exact versions of one compiler family with:

```bash
python3 -m plotting compare-versions \
  --kernel naive_gemm \
  --compiler gcc \
  --versions 14.2.1 16.2.0 \
  --q1q3
```

This also works with `clang`, `nvhpc`, and `nvcc`. Each version gets its own bar
and a shade of the compiler's color, in the order passed to `--versions`.
Legends show the versions and timing values. Missing measurements leave gaps
with `no data` legend entries; a version missing from all selected data is an
error. Duplicate runs for the same version and plot point are still rejected.

The command accepts the summary filters, `--metric`, `--stat`, `--x-parameter`,
and either `--q1q3` or `--trim-percent`. Statistics are calculated independently
for each source CSV. Backends and incompatible run configurations are kept in
separate figures. Output directories start with `compare-versions` and include
the backend and compiler tags. There is still one image per metric and
configuration, containing all thread rows; no separate images per version are
created. Ordinary `summary` and `trace` commands retain their version filtering.

### Compare kernel implementations

Compare two or more kernels using matching compiler versions and run configurations:

```bash
python3 -m plotting compare-kernels \
  --kernel naive_gemm gemm_simd loop_gemm \
  --q1q3
```

Add `--compiler-tag gcc-16.2.0` to select one compiler version, or use the usual
compiler, backend, architecture, size, blocks, threads, metric, and statistic
filters. Each compiler/version and backend gets separate figures. Bars follow
the order of `--kernel`, use shades of the compiler's existing color, and show
kernel names and timing values. Size columns have independent scales shared
across thread rows. Missing points are labeled `no data`; missing requested
kernels produce an error. Data from different compiler versions or launch
configurations is not pooled. Separate names with spaces or commas; `--kernels`
remains an alias for `--kernel`. At least two distinct names are required.
Outputs use:

```text
results/plots/<architecture>/<kernel1>+<kernel2>+.../compare-kernels-<selection>-<stat>_<configuration>/<metric>.png
```

### Sample traces

Plot every raw timing sample in its original within-run order with:

```bash
python3 -m plotting trace \
  --input results/raw \
  --output results/plots
```

or just:

```bash
python3 -m plotting trace
```

Trace plots are always untrimmed and are written under:

```text
results/plots/<architecture>/<kernel>/trace_<compilers>_<configuration>/
```

Trace paths contain no `trim-0` component. Compiler tags, kernel parameters,
and compact run controls are stored in the directory name; each file is named
only after its metric.

The command creates separate figures for `htod_ms`, `allocation_ms`,
`dtoh_ms`, and `kernel_ms`. Matching implementations share a figure and retain
their fixed colors. The x-axis is the original sample index; CUDA sample `N`
and OpenMP sample `N` indicate independent within-run positions.
Unconnected points show every sample, including outliers and one-sample runs.
Each implementation also has a dashed horizontal line at the arithmetic mean
of values between its 25th percentile (Q1) and 75th percentile (Q3), inclusive.
The legend sits above the plotting area, spans its width, and combines each
compiler/version with its Q1-Q3 mean in one entry.

Positive timings use a base-10 logarithmic y-axis. When zero and positive
timings occur together, the axis uses symlog: linear near zero and logarithmic
above it. The linear threshold is one-tenth of the smallest positive timing
in the figure. All-zero traces retain a linear axis. The y-axis label identifies
the scale, and all samples remain visible without changing their timing values.

Trimming is disabled by default. When `--trim-percent 5` is used, each result
file is handled independently: the samples with the largest absolute distance
from that run's median for the selected metric are excluded in memory. Raw CSVs
are never changed.

Q1 and Q3 are calculated independently for each source CSV and timing metric.
These summary filenames begin with `q1q3`; the two selection flags are mutually
exclusive.

Plots consistently use green for CUDA, blue for OpenMP Clang, yellow for
OpenMP nvc++, and red for OpenMP GCC. Unknown compiler combinations use gray.

## Add a kernel

Implement `common/kernel_interface.hpp` in `kernels/<name>/kernel.cu` and/or
`kernel.cpp`, export `create_kernel()`, add an `add_benchmark_kernel` call in the
kernel directory, and register that directory in `kernels/CMakeLists.txt`.

## Tests

```bash
python3 -m unittest discover -s tests/python
ctest --test-dir build/cuda-sm80 --output-on-failure
ctest --test-dir build/openmp-clang-sm80 --output-on-failure
```

GPU tests require compatible hardware and reject OpenMP host fallback.

## Asynchronous FP32 heat diffusion

`heat_diffusion_async` uses the same FP32 stencil, fixed halo, initial field,
steps, and full FP64 reference validation as `heat_diffusion_float`. CUDA submits
all steps to the same default stream, checks each launch, and synchronizes once
after the final submission. Each step therefore consumes the completed output
of the preceding step. OpenMP submits `target ... nowait` tasks with a shared
`depend(inout: dependency_token)` chain and finishes with one `taskwait`.
Pointer values are captured for each task before exchanging the two buffer
roles. Transfers retain the synchronous timing and completion rules.

For this kernel only, **`allocation_ms` means the host duration of submitting
all time steps**, including launch checks or OpenMP task creation. Physical
buffer allocation is performed before the timed transfers and is excluded from
this field. `kernel_ms` measures the full host interval from starting evolution
through final completion; it includes the enqueue interval. These two fields
overlap and must not be added together. `htod_ms` and `dtoh_ms` retain their
usual meanings. Warmups follow the same submission and final completion path.

A CUDA stream can apply submission backpressure, and OpenMP permits target
tasks to execute immediately even with `nowait`. Consequently, the enqueue
measurement can include runtime waits or actual execution; it is not a promise
that the host queued every step before the device started. The steps remain
sequential because each depends on the preceding field. Removing intermediate
host waits does not permit independent execution of dependent stencil steps.
Unsupported compiler directives remain build errors, and OpenMP initialization
rejects host fallback.

On node09, build existing presets and submit the matching GPU sweep:

```bash
./build_sm80.sh
./submit_node09.sh configs/heat_diffusion_async_a30.yaml
```

The config requests 256, 512, 1024, and 2048 interior cells per side, 1000 steps,
128 blocks, 128/256 threads, all configured GPU compiler versions, and 100
samples in batches of 20. Plot with:

```bash
python3 -m plotting summary --kernel heat_diffusion_async --batch-size 20
```

### CPU GEMM and heat diffusion

`naive_gemm` and `heat_diffusion_float` also provide `kernel_cpu.cpp` sources,
selected by the `openmp-cpu` backend and `cpu` architecture. Their CPU configs
are `configs/naive_gemm_cpu.yaml` and `configs/heat_diffusion_float_cpu.yaml`.
Each requests 32 and 64 actual OpenMP workers, `blocks: [1]`, and 100 samples
in batches of 20, using only GCC 16.2.0. These worker
counts are not divided by the GPU warp size. `size` remains the square matrix
or interior grid dimension; heat diffusion retains its fixed one-cell halo
and 1000 steps per sample.

CPU GEMM uses explicit `i-k-j` loops. Threads own distinct output rows; the
innermost `j` loop uses `omp simd`, traversing contiguous rows of B and C.
Each sample clears C before timing the multiplication so repeated samples do
not accumulate previous results. This loop order differs from the GPU naive
implementation's `i-j-k` output accumulation and should be considered when
comparing their execution times.

CPU heat diffusion uses one parallel region for the whole evolution. An
`omp for` distributes interior rows and `omp simd` handles contiguous columns.
The implicit barrier at the end of each row loop completes a time step before
the next one reads its results. Each worker swaps its private input/output
pointers after that barrier, so pointer swapping needs no extra shared update
or barrier. The initial field, FP32 update, fixed boundaries, and full FP64
reference validation match the GPU float implementation.

CPU `allocation_ms` measures allocating the per-sample output/work buffers.
Input creation, field restoration, and GEMM output zeroing happen outside both
allocation and computation timing. Kernel timing includes the complete
parallel multiplication or all heat time steps, including required barriers.
Both transfer metrics are zero because these implementations use host memory.
Validation runs outside timing. No CPU performance improvement is assumed
without measurements.


### Building, running, and plotting CPU benchmarks

CPU OpenMP uses GCC 16.2.0 through the `openmp-cpu-gcc16` preset,
with its own build directory and matching host runtime libraries. Build and
queue the CPU configurations with:

```bash
./build_cpu.sh
./submit_node09.sh configs/naive_gemm_cpu.yaml configs/heat_diffusion_float_cpu.yaml
```

The preset enables host OpenMP with `-O3`, `-DNDEBUG`, `-fopenmp`, and
`-ffp-contract=fast`, without CUDA detection or NVIDIA offload probes.
The default build loads `setup_env.sh`. Both CPU configs select only
`gcc-16.2.0`; GPU compiler selections are configured separately.

CPU runs set `OMP_NUM_THREADS` to the selected worker count, disable dynamic
team sizing, and clear `OMP_TARGET_OFFLOAD` for that process. An inherited
`OMP_THREAD_LIMIT` below the requested count produces an explicit error.

`submit_node09.sh` selects CPU configs only when explicitly passed; the
no-argument default remains `configs/*_a30.yaml`. A CPU config requests its
largest worker count as Slurm `--cpus-per-task` (64 for the supplied configs).
Slurm must expose enough CPUs on node09, including hardware threads if needed.
A machine with 32 physical cores and 64 hardware threads does not by itself
guarantee that Slurm advertises 64 allocatable CPUs. If the scheduler rejects
that request, check the node/partition CPU configuration with the administrator
or first run a config restricted to 32 workers. The runner rejects a CPU
experiment requesting more workers than `SLURM_CPUS_PER_TASK`; it does not
silently execute 64 workers in a one-CPU allocation.

CPU raw CSVs are saved under
`results/raw/cpu/<kernel>/openmp-cpu-<compiler-version>/` using the same
batch naming and resume protocol. The existing metadata field
`gpu_architecture` contains `cpu` for CPU executables, preserving the result
schema. Plot CPU data with:

```bash
python3 -m plotting summary --kernel naive_gemm --architecture cpu \
  --backend openmp-cpu --batch-size 20
python3 -m plotting summary --kernel heat_diffusion_float --architecture cpu \
  --backend openmp-cpu --batch-size 20
```

Existing traces and kernel/version comparisons also accept `--backend openmp-cpu`.
CPU and GPU data remain separated by architecture in summaries, with the same
median of batch medians and quartile error bars.

## Heat diffusion with explicit host tasks

`heat_diffusion_task` is an FP32 experiment inspired by Valero-Lara et al.,
*OpenMP Target Task: Tasking and Target Offloading on Heterogeneous Systems*
([chapter](https://doi.org/10.1007/978-3-031-06156-1_35),
[author manuscript](https://www.osti.gov/servlets/purl/1885285)). The paper
uses TRSM and proposes a combined target-task construct. This benchmark
adapts its explicit-host-task/offload approach to the existing heat stencil;
it does not implement TRSM or assume the paper's speedups apply to heat.

A host `parallel` region contains one `single` producer. It creates one
`omp task` per complete heat step, with `depend(inout: dependency_token)`.
All tasks are siblings and share the dependency location. Each task captures
its input/output pointers and calls a host function that launches one
synchronous GPU target region. This keeps target outlining separate from
the task capture environment; it is a workaround candidate for the reported
NVHPC 26.5 launch abort, pending a successful node09 run.
The host task therefore completes only after the GPU step completes, allowing
the next dependent task to consume its output. A final `taskwait` and the
parallel-region completion finish all work before copying the result.

The two GPU grids remain allocated throughout evolution. Pointer roles
alternate without per-step grid transfers. The FP32 stencil, fixed halo,
initial field, size checks and full FP64 reference validation match
`heat_diffusion_float`. `threads` still selects GPU workers; `host_threads`
is a separate required parameter for the CPU task-scheduling team. The config
sets `host_threads: [2]` and requests two Slurm CPUs; CUDA retains its original
single-threaded host submission loop and ignores this OpenMP-only parameter. Dynamic
host team sizing is disabled, and initialization rejects a smaller team.
No explicit schedule, task priority, or task chunking is introduced. Steps
remain dependent and cannot execute concurrently on this single field.

CUDA intentionally includes `heat_diffusion_async/kernel.cu` under the new
benchmark name: same default stream, per-launch error checks and one final
completion synchronization, without host OpenMP tasks. Each CUDA transfer
still has its individual completion synchronization.

Timing follows `heat_diffusion_async`: `allocation_ms` is host task creation
time (CUDA submission time), excluding actual buffer allocation. The runtime
may execute tasks during creation, so this interval can include execution
or waits. `kernel_ms` covers the complete evolution through final completion,
including CPU parallel-region overhead in OpenMP. These intervals overlap;
do not add them. HtoD and DtoH remain separately timed. Warmups use the same
completion paths. Compiler warnings about unsupported directives remain
build errors, and host fallback is rejected.

Build on node09 with `./build_sm80.sh`; submit
`./submit_node09.sh configs/heat_diffusion_task_a30.yaml`. The submitter
reserves the CPU workers requested by `host_threads`. Direct sweeps inside
a Slurm allocation reject insufficient `SLURM_CPUS_PER_TASK`.

After collecting results, compare kernel execution times with:

```bash
python3 -m plotting compare-kernels \
  --kernel heat_diffusion_float heat_diffusion_async heat_diffusion_task \
  --compiler-tag clang-22.1.8 --backend openmp --batch-size 20 --metric kernel_ms
```

No performance claim is made until these variants have been measured.

## Transfers with pinned host memory

`transfer_kernel_pinned` repeats the `transfer_kernel` round trip using a
pinned host buffer. OpenMP creates a host allocator in `omp_default_mem_space`
with `omp_atk_pinned=omp_atv_true` and `omp_atk_fallback=omp_atv_null_fb`,
then uses `omp_alloc`/`omp_free` for the buffer. The fallback setting forbids
substitution of an ordinary allocator when the requested allocation cannot
be satisfied. This uses the OpenMP runtime's pinning implementation; it does
not call CUDA allocation APIs from the OpenMP kernel. CUDA allocates its
corresponding host buffer with `cudaMallocHost` and releases it with
`cudaFreeHost`. Both pinned variants use identical deterministic varied
FP32 inputs: `(int(i % 251) - 125) / 128.0f`. These values are exactly
representable, including negative values and zero. The pageable
`transfer_kernel` uses the same pattern for matching comparisons. Historical
baseline CSVs used constant `1.0f` values; recollect the baseline with the
updated executable for a strict comparison with the pinned variant.

Host allocation/pinning and initial filling happen once in `initialize()`,
outside all recorded stages. Each warmup or sample performs one fresh device
allocation, HtoD copy, DtoH copy, and device free. `allocation_ms` still
measures only device allocation, so it has the same meaning as the baseline.
Transfers are synchronous; CUDA checks a `cudaDeviceSynchronize()` after
each individual copy in measured and warmup paths. There is no computation
launch, so `kernel_ms` is zero. The final returned buffer is checked in full
for finite values and exact equality to that input pattern in `validate()`,
outside timing.

The matching config is `configs/transfer_kernel_pinned_a30.yaml`: 512 MiB,
1 GiB and 23 GiB (the `size` parameter counts 4-byte float elements), one
block/thread, 100 samples in batches of 20 and one warmup. It explicitly
requests NVCC 13.3.73 plus GCC 14/16, Clang 14/22 and NVHPC.
A compile/link capability probe reports a missing target if an OpenMP
compiler cannot provide the allocator API. Successful compilation does not
prove runtime support: initialization reports an error if the pinned
allocator or requested pinned buffer cannot be obtained. No pageable-memory
substitute is used. NVHPC's published documentation lists the allocator
creation/destruction routines as unsupported; the probe/runtime will make
that limitation visible for the installed version.

The host pinning contract and its implementation are runtime dependent;
OpenMP API success is not an independent physical-page-lock or CUDA-DMA
registration check. Pinning can fail because of runtime support, locked
memory limits, or available memory, especially at 23 GiB. This benchmark
measures the runtime's pinned-allocation path; it does not establish a speedup
or promise identical pinning mechanisms across compilers.

After syncing, build and submit on node09:

```bash
./build_sm80.sh
./submit_node09.sh configs/transfer_kernel_pinned_a30.yaml
```

A comparison with the existing pageable-host baseline can be plotted after
collecting matching results, for example:

```bash
python3 -m plotting compare-kernels \
  --kernel transfer_kernel transfer_kernel_pinned \
  --compiler-tag gcc-16.2.0 --backend openmp --batch-size 20 \
  --metric htod_ms --metric dtoh_ms
```

## NVHPC transfer allocation flag experiment

`transfer_kernel_nvhcp` keeps the requested name and is a literal copy of the
OpenMP `transfer_kernel` source apart from its reported benchmark name. Its
NVHPC-only OpenMP target adds `-gpu=mem:separate:pinnedalloc` during both
compilation and linking. This flag is local to the new target; the baseline
target keeps its preset flags. The code still allocates its host buffer with
`new[]` and releases it with `delete[]`. It does not use the explicit OpenMP
pinned allocator from `transfer_kernel_pinned`. This experiment relies on
the compiler flag to change host allocation behavior; source validation does
not independently verify physical page locking.

Inputs, host timing boundaries, device allocation, synchronous transfers,
full final-output validation, and the zero `kernel_ms` metric match the
baseline. Host allocation happens once during initialization, outside recorded
metrics; `allocation_ms` remains device allocation time.
The config `configs/transfer_kernel_nvhcp_a30.yaml` selects NVHPC 26.5.0,
512 MiB/1 GiB/23 GiB, 100 samples in batches of 20, and one warmup.
No CUDA or CPU target is added for this compiler-flag-specific experiment.

Build and submit on node09 after syncing:

```bash
cmake --preset openmp-nvhpc-sm80
cmake --build --preset openmp-nvhpc-sm80 --target transfer_kernel_nvhcp_openmp --parallel 4
./submit_node09.sh configs/transfer_kernel_nvhcp_a30.yaml
```

Compare measured transfer times after collecting both variants:

```bash
python3 -m plotting compare-kernels \
  --kernel transfer_kernel transfer_kernel_nvhcp \
  --compiler-tag nvhpc-26.5.0 --backend openmp --batch-size 20 \
  --metric htod_ms --metric dtoh_ms
```

No speedup or runtime pinning result has been established by adding this flag.
