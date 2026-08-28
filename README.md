# CUDA and OpenMP Kernel Benchmarks

This project builds the same kernel interface for CUDA and OpenMP NVIDIA GPU
offload, then runs compiler-aware experiments from Python. Each benchmark
configuration produces one CSV file.

Compiler flags are set explicitly in `CMakeLists.txt` and the files under
`cmake/`; benchmark targets do not rely on CMake's cached Release flags.

The implemented kernels are `test_kernel` and `transfer_kernel`.
`transfer_kernel` measures one device allocation and one transfer in each
direction without launching computation; its `kernel_ms` value is always zero.
`kernels/saxpy` is not part of the build.

## Local build (`sm_75`)

```bash
cmake --preset cuda-sm75
cmake --build --preset cuda-sm75

cmake --preset openmp-clang-sm75
cmake --build --preset openmp-clang-sm75
```

The local GCC installation has no NVIDIA offload target. Its OpenMP GPU
configuration is intentionally rejected rather than allowed to fall back to
the CPU.

## A30 build (`sm_80`)

Configure only presets for compilers installed with NVIDIA offload support:

```bash
cmake --preset cuda-sm80
cmake --build --preset cuda-sm80

cmake --preset openmp-clang-sm80
cmake --build --preset openmp-clang-sm80

cmake --preset openmp-gcc-sm80
cmake --build --preset openmp-gcc-sm80

cmake --preset openmp-nvhpc-sm80
cmake --build --preset openmp-nvhpc-sm80
```

The A30 Clang preset uses `clang++-14` and explicit NVPTX OpenMP offload flags.
The compiler must have its matching `libomp` and `libomptarget` runtime installed.

If a compiler is not on `PATH`, override it at configuration time, for example:

```bash
cmake --preset openmp-clang-sm80 -DCMAKE_CXX_COMPILER=/path/to/clang++
```

## Run benchmarks

Run directly from the source tree:

```bash
python3 -m bench list

python3 -m bench run \
  --kernel test_kernel \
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

The Python launcher runs every OpenMP executable with
`OMP_TARGET_OFFLOAD=MANDATORY`. If target offload is unavailable, the OpenMP
runtime terminates the benchmark, Python reports the failure, and no result CSV
is written. Set the same environment variable when invoking an OpenMP
executable directly.

Run a matrix from YAML:

```bash
python3 -m bench sweep --config configs/test_kernel_local.yaml

python3 -m bench sweep --config configs/transfer_kernel_local.yaml
```

Equivalent A30 configurations are available in `configs/test_kernel_a30.yaml`
and `configs/transfer_kernel_a30.yaml`.

Install the optional command name in a virtual environment with:

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/kernel-bench list
```

## Results

Each configuration is stored as one CSV under:

```text
results/raw/<kernel>/<backend>/<compiler>/<architecture>/
  <kernel-parameters>__blocks-N__threads-N__samples-N__warmups-N.csv
```

`--blocks` controls CUDA launch blocks and OpenMP `num_teams`. It defaults to
128. CUDA kernels use a grid-stride loop so every input element is processed.

`kernel_ms` uses host elapsed time around synchronous kernel execution for both
backends.

With `--warmups 0`, no preliminary OpenMP target region or data transfer
executes before sample zero.

Running the same configuration again replaces that CSV. Failed runs print an
error and do not create a result file. Generated raw results and build
directories are ignored by Git.

## Plot results

Install the plotting dependencies with:

```bash
python3 -m pip install -e '.[plotting]'
```

Create separate average comparison PNGs for all four raw timing columns:

```bash
python3 -m plotting summary \
  --input results/raw \
  --output results/plots \
  --trim-percent 5 \
  --stat mean
```

The command writes one plot each for `htod_ms`, `allocation_ms`, `dtoh_ms`, and
`kernel_ms` for every kernel found below the input directory. Kernels are never
combined: their names are included in plot titles and output directories. Pass
`--kernel` or `--metric` one or more times to plot only selected values.

Plots are organized by kernel and trim percentage:

```text
results/plots/<architecture>/<plot-type>/<kernel>/trim-<percent>/
```

For example, 5% trimmed `test_kernel` plots are written under
`results/plots/sm80/summary/test_kernel/trim-5/`. Kernel, architecture, plot
type, and trim names are omitted from the PNG filenames because the directories
already identify them.

The x-axis defaults to `size`, or to the kernel's only filename parameter. Use
`--x-parameter NAME` when a kernel has multiple parameters. Any other varying
parameters must be selected with `--param NAME=VALUE` so configurations are not
silently combined.

Plots are also separated by architecture, blocks, requested samples, and
warmups. These values appear in each title and filename. This prevents results
from incompatible run configurations from being pooled into one bar. Use
`--architecture`, `--blocks`, `--samples`, or `--warmups` to select specific
configurations.

### Sample traces

Plot every raw timing sample in its original within-run order with:

```bash
python3 -m plotting trace \
  --input results/raw \
  --output results/plots
```

Trace plots are always untrimmed and are written under:

```text
results/plots/<architecture>/trace/<kernel>/trim-0/
```

The command creates separate figures for `htod_ms`, `allocation_ms`,
`dtoh_ms`, and `kernel_ms`. Matching implementations share a figure and retain
their fixed colors. The x-axis is the original sample index; CUDA sample `N`
and OpenMP sample `N` indicate independent within-run positions, not
synchronized or paired measurements. Unconnected points show every sample,
including outliers and one-sample runs. Each implementation also has a dashed
horizontal line at the arithmetic mean of values between its median (Q2) and
75th percentile (Q3), inclusive.

Trimming is disabled by default. When `--trim-percent 5` is used, each result
file is handled independently: the samples with the largest absolute distance
from that run's median for the selected metric are excluded in memory. Raw CSVs
are never changed.

Use `--q2q3` instead of `--trim-percent` to summarize only values inclusively
between each run's median (Q2) and 75th percentile (Q3):

```bash
python3 -m plotting summary --q2q3
```

Q2 and Q3 are calculated independently for each source CSV and timing metric.
These figures are written under `trim-q2q3/`. The two selection flags are
mutually exclusive.

Plots consistently use green for CUDA, blue for OpenMP Clang, yellow for
OpenMP nvc++, and red for OpenMP GCC. Unknown compiler combinations use gray.

## Add a kernel

Implement `common/kernel_interface.hpp` in `kernels/<name>/kernel.cu` and/or
`kernel.cpp`, export `create_kernel()`, add an `add_benchmark_kernel` call in the
kernel directory, and register that directory in `kernels/CMakeLists.txt`.

## Tests

```bash
python3 -m unittest discover -s tests/python
ctest --test-dir build/cuda-sm75 --output-on-failure
ctest --test-dir build/openmp-clang-sm75 --output-on-failure
```

GPU tests require compatible hardware and reject OpenMP host fallback.
