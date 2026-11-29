# Experiment 3: Matrix Multiplication

## What this experiment does

This experiment compares matrix-multiplication performance across matrix sizes,
numeric types, and BLAS thread limits.

It tests:

- Float32 matrix multiplication
- Float64 matrix multiplication
- Matrix sizes from 64 x 64 through the configured maximum
- Single-threaded and multithreaded execution
- Optional Linux `perf` hardware counters

## What is measured

For each matrix size, dtype, and thread limit, the experiment records:

- Median execution time
- Minimum and maximum execution time
- Standard deviation
- Individual timing samples
- GFLOPS/s
- A nominal input/output traffic estimate
- Working-set size
- CPU cache sizes
- Optional `perf` cache, instruction, and cycle counters

## Metrics

The experiment estimates floating-point work as `2 * side^3` operations.
GFLOPS/s is this operation count divided by execution time.

The nominal input/output value assumes three matrices are transferred:
the two inputs and one output. It is a logical traffic estimate, not measured
DRAM bandwidth.

## Hardware counters

When supported and permitted, `perf` runs each selected large single-threaded
configuration in a separate process.

The counter scope includes runner setup, so small-workload counter totals should
be interpreted cautiously. If `perf` is unavailable or its events fail, the
benchmark continues without counter data.

## How to interpret the results

Results are machine-specific and depend on CPU, NumPy's BLAS implementation,
thread configuration, cache topology, and system load.

## Generated artifacts

Running the experiment writes:

- `artifacts/experiment-03/03_matrix_multiply.csv`
- `artifacts/experiment-03/03_matrix_multiply.csv.metadata.json`

The plot script writes:

- `artifacts/experiment-03/03_gflops.png`
- `artifacts/experiment-03/03_dtype_comparison.png`
- `artifacts/experiment-03/03_thread_scaling.png`
- `artifacts/experiment-03/03_cache_misses.png` when counter data is available
