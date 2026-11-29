# Experiment 2: NumPy Memory Layouts

## What this experiment does

This experiment compares the performance of NumPy reductions across arrays with
different memory layouts and access patterns.

It tests:

- Row sums on C-contiguous arrays
- Row sums on Fortran-contiguous arrays
- Column sums on C-contiguous arrays
- Column sums on Fortran-contiguous arrays
- Reductions on a transposed view
- Reductions on a strided slice
- Repeated reductions on a transpose view versus a copied contiguous array

The square matrix size grows from 32 x 32 through the configured maximum.

## Memory layouts and access patterns

- **C-order:** Elements are stored contiguously by row.
- **Fortran-order:** Elements are stored contiguously by column.
- **Transpose view:** `array.T` changes row and column interpretation without
  copying the original array.
- **Strided slice:** `array[:, ::2]` skips every other column.
- **Copy and reuse:** `np.ascontiguousarray(array.T)` copies the transposed
  data once, then performs one or four reductions on the contiguous copy.

## What is measured

For each matrix and variant, the experiment records:

- Median execution time
- Minimum and maximum execution time
- Standard deviation
- Individual timing samples
- Latency per accessed element
- Logical input throughput
- Matrix and working-set sizes
- Array strides and contiguity flags
- CPU cache sizes

The copy-versus-view cases are timed once and four times to show whether
copying the transposed data can be amortized across repeated reductions.

## Goal

The goal is to show how memory layout and stride affect performance for
mathematically equivalent NumPy reductions.

The results can reveal which access direction is contiguous and whether
extra copying is cheaper than repeatedly operating on a non-contiguous view.

## How to interpret the results

The throughput values are logical element throughput, not measured DRAM
bandwidth. Copy timings include the copy operation and are specific to the
NumPy implementation, BLAS configuration, and CPU recorded in the metadata.

## Generated artifacts

Running the experiment writes the CSV and metadata JSON to:

- `artifacts/experiment-02/02_memory_layouts.csv`
- `artifacts/experiment-02/02_memory_layouts.csv.metadata.json`

The plot script writes:

- `artifacts/experiment-02/02_latency.png`
- `artifacts/experiment-02/02_throughput.png`
- `artifacts/experiment-02/02_copy_breakeven.png`
