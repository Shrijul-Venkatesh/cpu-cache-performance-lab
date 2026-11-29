# CPU Cache Performance Lab

Small, reproducible experiments for studying how memory access patterns, NumPy
array layouts, and matrix multiplication interact with CPU caches and threading.
Results are machine-specific; compare runs only when their hardware and software
metadata are understood.

## Setup

Python 3.10 or newer is recommended. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Experiments and interpretation

1. **Cache hierarchy** compares sequential reads, fixed strides, random gathers,
   and dependent pointer chasing over increasing array sizes. The working-set
   column includes the index array for gather and pointer-chase cases.
   `latency_per_element_ns` is an amortized cost for sequential and gather
   patterns; pointer chasing is the latency-oriented measurement, though its
   dependent index and data loads mean it is not a single-load latency.
2. **Memory layouts** compares row and column reductions on C- and Fortran-order
   arrays, transposed views, and strided slices. Copy-and-reuse cases include
   the copy cost once and then reuse the contiguous copy for one or four
   reductions.
3. **Matrix multiplication** compares `float32`/`float64`, matrix sizes, and
   BLAS thread limits. `nominal_input_output_GB_s` is a calculation based on
   reading two inputs and writing one output; it is **not measured DRAM
   bandwidth**. `perf` counters are process totals from a separate runner and
   include runner setup, so interpret small-workload counts cautiously.

Cache sizes are read from Linux sysfs when available; otherwise labeled
fallback values are used. Cache capacities and sharing differ by CPU, and
measurements can also vary with CPU frequency scaling, background load,
affinity, BLAS implementation, and operating system. Treat results as
observations on the recorded system, not universal constants.

Cache-experiment throughput counts eight useful bytes per target element. It
does not include index-array reads, cache-line overfetch, or other physical
memory traffic, so it should not be read as measured DRAM bandwidth.

## Assumptions

- Measurements were recorded on a 12th Gen Intel Core i7-12650H system with
  16 logical CPUs, 10 cores, and 16 GiB of system memory.
- Linux reported 48 KB L1 data cache, 1280 KB L2 cache, and 24 MB L3 cache
  per the cache topology used by the experiments.
- The recorded environment used Linux 7.0.0, Python 3.12.3, NumPy 2.5.5,
  Numba 0.68.1, and OpenBLAS 0.3.34 with 16 BLAS threads available.
- Repeated timings use the median of 10 samples unless a command specifies
  otherwise. Warm-up runs and cache-flushing behavior follow each benchmark.
- Matrix correctness is checked with NumPy; arithmetic tolerances, not exact
  bitwise equality, are assumed.
- Floating-point work is estimated as `2 * n^3` operations for matrix
  multiplication. GFLOPS/s is an estimated compute rate.
- Nominal input/output throughput and logical payload throughput are calculated
  estimates, not measured DRAM or memory-controller bandwidth.
- Matrix-multiply thread counts are limited with `threadpoolctl`; CPU affinity,
  frequency scaling, background load, and BLAS scheduling can affect runs.
- Linux `perf` hardware counters are optional. Unavailable counters are left
  blank, and process-level counter totals include runner setup.
- Results describe this machine and software combination; they are not universal
  cache, layout, or BLAS performance constants.

