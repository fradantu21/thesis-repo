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

The implemented kernels are `vector_add` , `transfer_kernel`, `naive_gemm` and `naive_gemm_collapse`.
`transfer_kernel` measures one device allocation and one transfer in each
direction without launching computation; its `kernel_ms` value is always zero.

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

Use `--skip-existing` to run only combinations whose destination CSV is missing:

```bash
python3 -m bench sweep \
  --config configs/naive_gemm_collapse_a30.yaml \
  --skip-existing
```

The check uses the exact result path, including architecture, kernel, backend,
compiler version, kernel parameters, blocks, threads, samples, and warmups.
It checks for an existing file only; CSV contents are not revalidated.
Skipped combinations print `Skipping existing result: <path>`.
To use another destination, pass `--results-root /path/to/results` before `sweep`.

Install the optional command name in a virtual environment with:

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/kernel-bench list
```

## Results

Each configuration is stored as one CSV under:

```text
results/raw/<architecture>/<kernel>/<backend>-<compiler>/
  <kernel-parameters>_bN_tN_sN_wN.csv
```

All four timing columns use fixed-point notation with exactly six decimal
places, including trailing zeros (for example, `2.500000` and `0.000000`).
Timings are in milliseconds; the sample index is an integer.

The compact filename controls are `b` for blocks/teams, `t` for threads, `s`
for samples, and `w` for warmups. For example:

```text
results/raw/sm80/naive_gemm/openmp-clang-14.0.0/
  size-256_b128_t256_s100_w10.csv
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

Running the same configuration again replaces that CSV unless the sweep uses
`--skip-existing`. Failed runs print an error and do not create a result file.

## Plot results

Summary and trace legends include the compiler version, for example
`OpenMP GCC 16.2.0`. Implementation colors and plot layouts are retained.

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
