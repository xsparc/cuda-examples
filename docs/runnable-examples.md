# Runnable part-one examples

The 9 December 2026 audit found four notebooks, no automated checks, and no open
PRs or issues. Baseline: `66dd7917d036ef609b8a78e9be6e4d300f572faf`.
The next useful step is a repeatable execution path through the existing subject
matter. Historical notebooks are preserved; this milestone does not certify their
old captured results or unpinned installation cells.

The package separates numerical kernels, host validation, and the file CLI.
Grid-stride addition deliberately caps the block count so large arrays exercise
multiple indices per thread. Image contrast maps columns to CUDA's x coordinate
and rows to y; explicit bounds handle partial tiles. Device-to-host copies complete
the work before returning. Inputs are finite float32 values; image values are
normalized to [0, 1]. Both APIs accept non-contiguous views by making contiguous
host copies and preserve the caller's input. Vector addition follows float32
arithmetic, including overflow for extreme finite operands.

The CLI loads NumPy arrays with pickling disabled and creates a new output file.
It rejects invalid input and existing destinations. Backend selection occurs before
Numba import: `--simulate` is explicit and there is no automatic GPU fallback.
The Python API follows `NUMBA_ENABLE_CUDASIM` set before import.

## Verification boundaries

NumPy provides an independent numerical oracle. Tests cover empty and one-element
vectors, partial blocks, forced grid strides, strided inputs, rectangular and empty
images, partial tiles, gain limits, malformed input, nonfinite values, launch
parameter limits, real file output, preservation of inputs and existing outputs.
The same numerical suite runs on a local GPU; an additional CLI test requires its
backend report to be CUDA. Hosted Windows/Linux CI uses the CPU simulator across
Python 3.12 and 3.14. Simulator execution is not device compilation or a benchmark.

The dependencies are pinned in `uv.lock`; CUDA compiler wheels are an optional
`gpu` extra. The small CUDA runtime library wheel is a base dependency because
Numba CUDA 0.30.4 queries its runtime version even when importing the simulator.
This keeps simulator CI independent of a separately installed driver/toolkit.
The project adds no telemetry and performs no device configuration changes.

Actual GPU compilation exposed a `numba-cuda` 0.30.4 reference to `numpy.row_stack`,
which is absent from NumPy 2.5.5. The lock therefore uses NumPy 2.3.5 rather than
claiming the newest resolvable dependency combination is supported. Log contrast
uses `log1p(pixel) / log(2)` to preserve small normalized values instead of losing
precision in float32 `1 + pixel`. Mypy checks the host and CLI; CUDA intrinsics are
checked by Numba's device compiler and the numerical tests.

Direction sources, checked 9 December 2026:

- [NVIDIA installation guidance](https://nvidia.github.io/numba-cuda/user/installation.html)
  identifies the maintained package, toolkit dependencies and driver requirements.
- [CUDA simulator documentation](https://nvidia.github.io/numba-cuda/user/simulator.html)
  explains how to select simulation and why it does not substitute for GPU checks.

The sum lab now exercises a two-level shared-memory reduction with a
bounded grid and neutral values for idle lanes. Simulator tests cover tails,
invalid inputs and multi-block sums. Hardware timing remains separate. The repository currently has no license file;
choosing redistribution terms remains an owner decision.

## Input limits

Each CLI input is a single native float32 NPY v1 or v2 vector or image
with at most 16,777,216 elements and no larger individual dimension.
The loader checks the header against the exact byte count before a CUDA
transfer. It preserves Fortran order and refuses trailing data and archives.
The kernels pack even reversed one-element views into positive-stride storage.

## Histogram contention

Each 64-thread block initializes 16 shared counters, synchronizes, and scatters
pixel votes using atomic addition. A second barrier precedes the global merge.
This limits global updates to 16 per block even on a single-color image.
The host bounds the total pixel count to prevent int32 overflow. Simulator
tests compare boundaries and repeated pixels against NumPy. GPU throughput
and hardware execution remain separate measurements.

## Transpose through shared memory

A 16 by 16 block loads neighboring columns into a tile with a padded pitch of
17 floats. After the barrier each lane reads the exchanged tile coordinates
and writes along an output row. Tail lanes participate in both barriers.
The second barrier protects tiles reused by the same block. Compare against
`image.T.copy()` on rectangular and partial tiles before timing real hardware.
