# Heat diffusion profiling audit — 2026-11-03

Scope: fetched node09 sm80 profiles at N=2048, 128 requested blocks/teams,
1000 steps; 256 requested threads except synchronous GCC SIMD with 8
OpenMP workers. OpenMP task cases use four host workers.

| Study | Expected | Present and usable | Status |
|---|---:|---:|---|
| NCU synchronous | 4 | 4 | Readable full profiles; GCC has post-capture heap error |
| NCU asynchronous | 4 | 4 | Readable full profiles; GCC has post-capture heap error |
| NCU host-task | 4 | 4 | Complete |
| NSYS synchronous | 4 | 4 | Complete |
| NSYS asynchronous | 4 | 4 | Complete |
| NSYS host-task | 4 | 4 | Complete |
| NSYS GCC allocation step counts | 3 | 3 | Complete, including regenerated CSV and success markers |

For the twelve NSYS heat cases:

- Every compute function has exactly 1000 captured instances; initialization
  kernels were distinguished from the stencil evolution.
- All twelve application CSV rows report `correct=true`.
- All SQLite databases pass `PRAGMA quick_check`; all twelve completion-marker
  report/SQLite SHA-256 checks match the fetched files.
- No nonzero CUDA API return values, diagnostic warnings or diagnostic errors
  were found in the twelve exported traces.
- Missing enqueue CSV column for the CUDA asynchronous and CUDA task references.
  Their GPU/API traces are usable, but they cannot directly supply the explicit
  host `enqueue_ms` comparison. Current source appends this field, so binary
  provenance/CSV compatibility needs checking before interpreting allocation_ms
  for these two executions. Do not relabel a timing field without verification.

All twelve NCU reports are now present and readable, with one expected
stencil kernel and 1767 metrics each. Required geometry, duration, scheduler,
active-lane, instruction and DRAM counters are present and finite. Ten reports
have success markers with matching hashes. The synchronous GCC SIMD and
asynchronous GCC cases (jobs 722589/722590) completed 53 profiling passes and
reported correct=true, then aborted with heap corruption during process
termination. Their full reports remain readable; per the user's instruction,
the post-capture GCC allocation/heap errors do not exclude their metrics.
No success markers were fabricated for those two cases.

The other latest NCU jobs have no errors. No additional NCU measurement is
needed for report coverage. Raw extraction is saved for subsequent analysis
in /tmp/heat-ncu-results-20261103.json. Earlier PATH failures are superseded
by the successful captures using /usr/local/cuda/bin/ncu.

## Recovered allocation study

The latest three NSYS captures completed and contain the requested
500/1000/1500 compute instances, with valid completion markers and hashes.
Postprocessing supports both a separate Driver API table and the unified
Runtime table with eventClass=1 (CUDA driver). Latest captures and times
below replace the initially recovered runs; do not mix them with older times.

| Steps | cuMemAlloc calls | cuMemFree calls | Allocation API ms | Free API ms | Combined API ms |
|---:|---:|---:|---:|---:|---:|
| 500 | 505 | 505 | 68.677494 | 61.041427 | 129.718921 |
| 1000 | 1005 | 1005 | 147.628461 | 114.834374 | 262.462835 |
| 1500 | 1505 | 1505 | 203.753591 | 170.153935 | 373.907526 |

Each individual count fits steps+5, not 2*steps+constant. Combined allocation
and free call counts fit 2*steps+10. Costs grow approximately with step count
in these single traced runs; no statistical claim of exact linearity is made.
Host API durations include waits/profiling effects and are not added to GPU
execution durations or interpreted as framework allocation_ms.

For comparison, the ordinary asynchronous/task GCC implementations at 256
requested threads each record 2004 allocations and 2004 frees for 1000 steps.
Do not generalize a two-allocation count to the synchronous SIMD variant.

All 27 planned capture reports are available for analysis: 12 NCU, 12 NSYS
heat cases, and 3 NSYS allocation cases. The remaining data-format limitation
is the missing explicit enqueue_ms CSV field in the two CUDA async references.
No measurements were run by the assistant, no success checkpoints were
invented, and the thesis was not edited during this audit.

## Matched Clang NSYS extension — 2026-11-04

All four additional captures from jobs722608--722611 are complete:
N256 synchronous/asynchronous/task(h2), N2048task(h2). Together with the
existing N2048 synchronous/asynchronous captures, they provide the requested
six-case comparison at1000steps,128teams,256GPUthreads,2hostworkers for tasks.
All six databases pass quick_check, match report/SQLite checkpoint SHA-256,
contain1000stencil instances at128x256 hardware geometry, report correct=true,
and have zero nonzero CUDA API return values. New .err files contain progress
output only. No profiler failures were found.

| Size | Variant | Host evolution ms | GPU stencil sum ms | GPU share % | Between-stencil gaps ms |
|---:|---|---:|---:|---:|---:|
|256|sync|80.586334|7.691235|9.544093|72.808729|
|256|async|195.288055|7.694397|3.940024|138.276195|
|256|task h2|100.851952|7.691297|7.626324|93.001199|
|2048|sync|413.807800|299.103662|72.280818|114.523857|
|2048|async|567.851013|276.500572|48.692450|211.718137|
|2048|task h2|486.183563|301.641364|62.042691|184.209744|

For N256 the mean stencil duration remains7.69us across modes, while host
elapsed time changes markedly. Task h2 reduces host duration versus async by
48.36% atN256 and14.38% atN2048, but remains slower than sync in both traces.
These are single profiled captures, not batch benchmark estimates. Between-
stencil gaps cover first-stencil start through last-stencil end; they are not
identical to host-minus-GPU residual, which also includes boundary work.
Default31capture report coverage is now complete (12NCU+16NSYS+3allocation).
No thesis edit or remote execution performed during this audit.
