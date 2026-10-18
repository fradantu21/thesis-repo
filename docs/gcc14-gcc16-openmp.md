# GCC 14 versus GCC 16: OpenMP and NVIDIA offload

Research date: 2026-10-09. Project compilers: GCC 14.2.1 and GCC 16.2.0.
The GCC 14.2.0 manual is the published baseline used for the 14 series.
This is a comparison of documented feature support and runtime behavior,
not an exhaustive audit of every compiler bug fix or the installations on node09.
No builds, tests, benchmarks, server commands, kernel changes, or TeX edits
were performed for this research.

## 1. A version number is not a feature checklist

| Compiler | Advertised `_OPENMP` macro | What it means here |
|---|---|---|
| GCC 14 | `201511` (4.5) | Also implements many 5.0, 5.1 and 5.2 features. |
| GCC 16 | `202111` (5.2) | Has broader 5.x coverage and selected 6.0 features; still has omissions. |

Consequently, “GCC 14 does not support OpenMP 5.0” is incorrect. Conversely,
GCC 16 is not a complete implementation of every feature in 5.2 or 6.0.
Compiler parsing, device code generation, runtime implementation, and hardware
capabilities are separate requirements. A backported feature in a particular
installation can differ from the release baseline.
Sources: [GCC 14 status](https://gcc.gnu.org/onlinedocs/gcc-14.2.0/libgomp/OpenMP-Implementation-Status.html),
[GCC 16 status](https://gcc.gnu.org/onlinedocs/gcc-16.2.0/libgomp/OpenMP-Implementation-Status.html).

## 2. Every documented change in the 5.x support tables

The three pairs of versioned tables were compared row by row. Supported,
partial, and unsupported below refer to the manuals, with device restrictions
discussed separately. Features introduced in GCC 15 are included because GCC 16
inherits them. Newly listed rows are identified rather than assuming their
absence from an older table proves lack of implementation.

### OpenMP 5.0

| Feature | GCC 14 | GCC 16 |
|---|---|---|
| `metadirective` | Unsupported | Supported |
| `declare variant` | Partial; SIMD context issues | Supported |
| `requires` | Partial; GPU unified shared memory unavailable | Supported, conditional on device capability |
| Standalone `allocate` directive | Selected C/Fortran allocations | Static allocations added in C/Fortran; C++ still unsupported |
| `allocate` clause | Partial | Supported; now effective on `target` |
| Fortran mappings with allocatable components | Partial | Supported |
| `declare mapper` | Unsupported | Initial C/C++ support |

Sources: [14 / 5.0](https://gcc.gnu.org/onlinedocs/gcc-14.2.0/libgomp/OpenMP-5_002e0.html),
[16 / 5.0](https://gcc.gnu.org/onlinedocs/gcc-16.2.0/libgomp/OpenMP-5_002e0.html).

### OpenMP 5.1

| Feature | GCC 14 | GCC 16 |
|---|---|---|
| Device context selection with `target_device` | Unsupported | Supported |
| Delimited C/C++ `declare variant`, including preprocessing elision | Not separately listed | Supported |
| Variant argument adaptation: `adjust_args`, `append_args` | Unsupported | Supported |
| `dispatch` | Unsupported | Supported |
| Loop transformations: `tile`, `unroll` | Unsupported | Supported |
| Alignment with standalone `allocate` | C/Fortran, excluding static objects | C/Fortran, including static objects |
| Iterators in mappings and `target update` | Unsupported | Limited C/C++ support |
| `interop` and runtime interoperability objects | Unsupported | Supported, with target-specific foreign runtimes |
| Interaction of device declarations with context selection | Not separately listed | Supported |
| Dynamic selection in `metadirective` | Not separately listed | Supported |
| Dynamic selection in `declare variant` | Not separately listed | Partial: restrictions on argument-dependent C/C++ expressions and nonconstant Fortran expressions |

Sources: [14 / 5.1](https://gcc.gnu.org/onlinedocs/gcc-14.2.0/libgomp/OpenMP-5_002e1.html),
[16 / 5.1](https://gcc.gnu.org/onlinedocs/gcc-16.2.0/libgomp/OpenMP-5_002e1.html).

### OpenMP 5.2: features and diagnostics

| Feature | GCC 14 | GCC 16 |
|---|---|---|
| Optional ending directive for `dispatch` | Unsupported | Supported |
| `uses_allocators` memory-space/trait modifiers | Unsupported | Partial: predefined allocators only |
| `otherwise` alias in `metadirective` | Unsupported | Supported |
| Flexible placement of `interop_types` | Unsupported | Supported |
| Nested mapper modifier in `declare mapper` | Not separately listed | Unsupported |
| No-argument `depobj` destruction deprecation | Not implemented | Not applicable: omission was restored in 6.0 |

GCC 16 additionally records the 5.2 deprecations for subtraction reductions,
map modifiers lacking comma separation, `declare target to`, the older Fortran
allocation form, the older allocator trait-array syntax, delimited device
declarations, and source/sink `depend` syntax. The metadirective `default`
deprecation is recorded too, but its table explicitly says both spellings
remain accepted without diagnostics. These entries concern syntax maintenance,
not faster kernels.
Sources: [14 / 5.2](https://gcc.gnu.org/onlinedocs/gcc-14.2.0/libgomp/OpenMP-5_002e2.html),
[16 / 5.2](https://gcc.gnu.org/onlinedocs/gcc-16.2.0/libgomp/OpenMP-5_002e2.html).

### Selected 6.0 / preview additions available by GCC 16

Compared with GCC 14, additions include `requires self_maps`, device UID
lookup functions, richer interoperability/dispatch syntax,
`omp_target_memset`, `omp_target_memset_async`, and
`assume`/`assumes` with `no_openmp_constructs`. The preview constant
`omp_default_device` is also documented. Some features listed under 6.0,
such as language attribute syntax, were already available in GCC 14;
their presence in the 6.0 table does not make them new in GCC 16.
Sources: [GCC 15 release](https://gcc.gnu.org/gcc-15/changes.html),
[GCC 16 release](https://gcc.gnu.org/gcc-16/changes.html),
[GCC 16 / 6.0](https://gcc.gnu.org/onlinedocs/gcc-16.2.0/libgomp/OpenMP-6_002e0.html),
[GCC 16 / TR14](https://gcc.gnu.org/onlinedocs/gcc-16.2.0/libgomp/OpenMP-Technical-Report-14.html).

Documentation discrepancy: the GCC 16 release notes report semicolon-separated
`uses_allocators`, but its 6.0 status table labels that syntax unsupported.
It should be probed on the installed compiler before relying on it. Likewise,
the chronology and 5.2 table differ over the restored no-argument `depobj`
form; the versioned table explains the 6.0 restoration.

## 3. Useful features that both versions already have

Both versions implement `loop`, SIMD constructs and reductions, allocator
APIs, `requires dynamic_allocators`, `use_device_addr`, and major tasking
features. GCC 14 already supports imperfectly nested collapse and many
5.1/5.2 additions: assumptions, device address clauses, `present` mappings,
asynchronous target copies, allocation/alignment functions, mapped-pointer
lookup, and team-limit APIs. Upgrading is not required just to use these.
Sources: [GCC 14 / 5.0](https://gcc.gnu.org/onlinedocs/gcc-14.2.0/libgomp/OpenMP-5_002e0.html),
[GCC 14 / 5.1](https://gcc.gnu.org/onlinedocs/gcc-14.2.0/libgomp/OpenMP-5_002e1.html),
[GCC 14 / 5.2](https://gcc.gnu.org/onlinedocs/gcc-14.2.0/libgomp/OpenMP-5_002e2.html).

Remaining gaps in both include OMPT/OMPD, C/C++ strided array sections,
several mapping corner cases, and host-created C++ virtual objects on devices.
Task affinity and atomic hints are documented as stubs. The target
`in_reduction` implementation has a `nowait` limitation. GCC 16 still lacks
the newer loop transformations `fuse`, `interchange`, `reverse`, `split`,
`stripe`, `groupprivate`, and the 6.0 relaxation of `loop`/`order(concurrent)`
restrictions. Current mainline documentation describes GCC 17 and must not
be treated as the GCC 16 checklist.
Sources: [GCC 16 / 5.0](https://gcc.gnu.org/onlinedocs/gcc-16.2.0/libgomp/OpenMP-5_002e0.html),
[GCC 16 / 6.0](https://gcc.gnu.org/onlinedocs/gcc-16.2.0/libgomp/OpenMP-6_002e0.html),
[GOMP chronology](https://gcc.gnu.org/projects/gomp/).

## 4. NVIDIA behavior that matters more than the advertised version

### Workers, SIMD lanes and ordinary arrays

Both NVPTX manuals describe OpenMP SIMD mapped to hardware threads and
OpenMP parallel workers mapped to warps, with 32 lanes per warp.
Consequently, the project's `threads` setting is not automatically equivalent
to CUDA threads per block. Runtime resource limits also constrain actual
launch dimensions. Outside SIMD, GCC's uniform SIMT mode preserves the
observable behavior of one active lane per worker.

This provides a plausible explanation for why the outer SIMD construct helps
`gemm_simd`: it exposes independent outputs to lanes. It does not establish
why GCC 16 is slower than GCC 14. Compiler decisions and generated GPU code
still need evidence.
Sources: [GCC 14 NVPTX](https://gcc.gnu.org/onlinedocs/gcc-14.2.0/libgomp/nvptx.html),
[GCC 16 NVPTX](https://gcc.gnu.org/onlinedocs/gcc-16.2.0/libgomp/nvptx.html),
[PTX compiler options](https://gcc.gnu.org/onlinedocs/gcc-16.2.0/gcc/Nvidia-PTX-Options.html).

GCC's OpenMP soft stack can use global backing storage. Therefore, a C++ array
shared among the team's OpenMP workers is not proof of CUDA shared-memory
placement. This distinction matters to `tiled_gemm_shared`; its array scope
establishes sharing, while generated code establishes memory placement.
[PTX compiler options](https://gcc.gnu.org/onlinedocs/gcc-16.2.0/gcc/Nvidia-PTX-Options.html).

### Allocator placement

GCC 14 already documents real low-latency GPU allocation with team-scoped
access. Its default pool is 8 KiB per team. `omp_low_lat_mem_alloc` itself
uses graphics memory because its access trait permits all threads.
`omp_cgroup_mem_alloc`, `omp_pteam_mem_alloc`, and `omp_thread_mem_alloc`
prefer low-latency memory but may fall back to graphics memory.
[GCC 14 NVPTX](https://gcc.gnu.org/onlinedocs/gcc-14.2.0/libgomp/nvptx.html).

The current `tiled_gemm` requests `omp_low_lat_mem_space` with `access:cgroup`
and `fallback:null_fb`: this avoids silently accepting graphics memory.
Its three 16×16 float tiles request 3 KiB. That fits the documented default
pool in isolation; runtime availability must still be checked. Increasing
`GOMP_NVPTX_LOWLAT_POOL` can reduce concurrent resident teams, so a larger
pool is not inherently faster.
[GCC 16 NVPTX](https://gcc.gnu.org/onlinedocs/gcc-16.2.0/libgomp/nvptx.html).

GCC 16 makes `allocate` effective for target private/firstprivate variables.
Standalone C++ `omp allocate` remains unsupported. Static allocation directives
in supported languages honor alignment but retain ordinary static storage.
These distinctions prevent treating every accepted allocation directive as
GPU shared memory.
[GCC 16 allocation](https://gcc.gnu.org/onlinedocs/gcc-16.2.0/libgomp/Memory-allocation.html).

### Transfers and unified memory

GCC 15 adds a GNU predefined pinned allocator and C++ allocator templates.
GCC 16 adds a GNU managed-memory allocator. Its pinned allocations can use
CUDA APIs, rather than relying solely on host page locking. These are
extensions and require the corresponding runtime.
Sources: [GCC 15 release](https://gcc.gnu.org/gcc-15/changes.html),
[GCC 16 release](https://gcc.gnu.org/gcc-16/changes.html).

GCC 14 removes NVPTX devices from consideration for a unified-shared-memory
requirement. GCC 16 permits it only when the devices support pageable-memory
access. An A30's compute capability alone does not establish that capability.
Managed allocation is a separate mechanism, with migration and fallback
behavior; it must not be assumed to have the same timing as explicit copies.
Sources: [GCC 14 NVPTX](https://gcc.gnu.org/onlinedocs/gcc-14.2.0/libgomp/nvptx.html),
[GCC 16 NVPTX](https://gcc.gnu.org/onlinedocs/gcc-16.2.0/libgomp/nvptx.html).

## 5. Candidates for this project's kernels

These are research recommendations, not implemented policies or measured
speedups. No schedule, chunk size, or SIMD width has been selected.

| Priority | Candidate | Availability | Why investigate / limitation |
|---|---|---|---|
| 1 | Device optimization reports and launch diagnostics | Both | Establish lane usage, missed transformations, actual workers and memory accesses before changing GEMM. |
| 2 | `omp unroll full` on the fixed 16-step tiled inner dot product | GCC 16, introduced in 15 | May reduce loop/index overhead; may increase register use and code size. No new reduction is required solely for unrolling. |
| 3 | `__restrict__` for demonstrably disjoint matrix pointers | Both | Helps alias analysis; incorrect promises invalidate correctness. Useful independently of OpenMP version. |
| 4 | Target `allocate` clause with an appropriate predefined allocator | Effective in GCC 16 | Alternative allocation experiment; variable ownership, team sharing and barriers must remain correct. Not a drop-in replacement for the custom allocator. |
| 5 | `omp tile sizes(...)` | GCC 16, introduced in 15 | Compiler-directed iteration blocking; does not create cooperative shared-memory loading or barriers. |
| 6 | `omp_alloc` with `ompx_gnu_pinned_mem_alloc` | GCC 15+; improved NVPTX behavior in 16 | Candidate for transfer benchmarks. Match CUDA host allocation policy and account for allocation costs. |
| 7 | `omp_target_memset` | GCC 16 | Useful for actual device initialization; do not zero C unnecessarily when every element is overwritten. |
| 8 | `omp_target_memcpy_rect` | Both | Useful for submatrices with pitch; existing whole contiguous copies do not need it. |
| 9 | `declare mapper`, `metadirective`, `declare variant` | Broader/initial support in 16 | Useful for structured data or explicit implementation selection; not an automatic GEMM optimization. |

Loop-transform support: [GCC 15 release](https://gcc.gnu.org/gcc-15/changes.html).
Allocation and memset: [GCC 16 release](https://gcc.gnu.org/gcc-16/changes.html),
[allocation semantics](https://gcc.gnu.org/onlinedocs/gcc-16.2.0/libgomp/Memory-allocation.html).
Aliasing: [GCC restricted pointers](https://gcc.gnu.org/onlinedocs/gcc/Restricted-Pointers.html).

For a GCC 14 counterpart to unrolling, investigate `#pragma GCC unroll`.
`GCC ivdep` asserts independence; it is not a valid shortcut around a real
dot-product dependency. `GCC novector` can help an explicitly named diagnostic
variant isolate vectorization, but would not be a default optimization.
[GCC loop pragmas](https://gcc.gnu.org/onlinedocs/gcc/Loop-Specific-Pragmas.html).

Inner `omp simd reduction(+:sum)` remains a separate experiment: it divides
the dot product and adds reduction work. Unrolling a sequential fixed-size dot
product does not by itself divide that reduction across lanes. Outer SIMD can
instead distribute independent output elements; the current `gemm_simd` uses
that latter arrangement. Adding either form to the cooperative tiled kernel
must preserve tile visibility and synchronization.

Persistent data regions, asynchronous pipelines, and managed memory may help
an application, but would change this benchmark's per-sample allocation/copy
contract. They belong in separately identified experiments. Keep floating-point
validation; no fast-math change is proposed.

## 6. Useful compilation and manual inspection options

Retain `-fopenmp`, `-foffload=nvptx-none` and the existing `sm_80` device option.
`-fopenmp-simd` alone does not generate offload execution.
[GOMP usage](https://gcc.gnu.org/projects/gomp/).

Optimization diagnostics:

```text
-fopt-info-omp-all
-fopt-info-vec-optimized
-fopt-info-vec-missed
-foffload-options=nvptx-none=-fopt-info-vec-all
```

Pass device diagnostics through `-foffload-options`; a host vectorization
report is not proof of GPU SIMD. Add them to both compile and link invocations
in a dedicated diagnostic build, since offload processing also happens during
linking. The existing presets already pass `BENCH_FLAGS` to both stages.
Options such as `-fdump-tree-omplower`, `-fdump-tree-ompexp`, and
`-save-temps=obj` can expose lowering and intermediate device code. Inspect
shared/global loads, shuffle/reduction sequences, and barriers. PTX is then
JIT compiled by the CUDA driver, so PTX inspection is not a complete account
of final machine instructions.
Sources: [GCC diagnostics](https://gcc.gnu.org/onlinedocs/gcc-16.1.0/gcc/Developer-Options.html),
[GCC 16 NVPTX](https://gcc.gnu.org/onlinedocs/gcc-16.2.0/libgomp/nvptx.html).

On node09, the user can inspect a selected existing executable with:

```bash
OMP_TARGET_OFFLOAD=MANDATORY GOMP_DEBUG=1 \
  build/openmp-gcc14-sm80/bin/naive_gemm__openmp__gcc-14.2.1__sm80 \
  --size 256 --blocks 128 --threads 128 --samples 1 --warmups 0 \
  > /tmp/gcc14-launch.out 2> /tmp/gcc14-launch.err
rg 'kernel.*launch' /tmp/gcc14-launch.err
```

Repeat using the GCC 16 executable for comparable launch diagnostics. This is
a diagnostic run, not a replacement benchmark measurement. If `rg` is absent
on node09, use `grep -E 'kernel.*launch'` instead.

Keep each GCC's `libgomp`, NVPTX plugin and C++ runtime matched to its compiler.
The project already discovers and embeds their paths in CMake. Identical
compiler flags do not guarantee identical GPU code or runtime launch choices.
GCC 15/16 release notes describe optimizer changes; none establishes the cause
of the observed GCC 16 slowdown. The project's explicit C++17 setting also
avoids differing default C++ language modes.

## Suggested next decision

First compare device reports and launch dimensions for the existing GCC 14/16
GEMMs. Then consider a separately named tiled-unroll experiment. These have a
more direct connection to the current kernels than adopting more complex
mapping, interoperability, or unified-memory APIs.
