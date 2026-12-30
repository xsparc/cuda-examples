# CUDA examples

Learn CUDA with runnable vector addition and grayscale image contrast examples.
The Python package uses NVIDIA's maintained `numba-cuda` target, explicit device
transfers, bounds-checked kernels, and independent NumPy regression tests.
The four original notebooks remain in `python/notebooks/` as historical material.

## Run without a GPU

Install Python 3.12–3.14 and uv, then:

```sh
uv sync --locked
uv run python -c "import numpy as np; np.save('a.npy', np.arange(33, dtype=np.float32)); np.save('b.npy', np.ones(33, dtype=np.float32))"
uv run cuda-examples add --input a.npy --other b.npy --output sum.npy --simulate
uv run python -c "import numpy as np; print(np.load('sum.npy'))"
```

The output reports `"backend": "simulator"`. The resulting vector is 1 through 33.
Output paths must be new. Inputs must be finite float32 arrays; `add` requires two
equally shaped vectors. Neither input is modified.

For log contrast on a normalized grayscale image:

```sh
uv run python -c "import numpy as np; np.save('image.npy', np.linspace(0, 1, 15, dtype=np.float32).reshape(3, 5))"
uv run cuda-examples log --input image.npy --output contrast.npy --gain 1 --simulate
```

This computes `gain * log2(1 + pixel)`. Images must be two-dimensional with values
between zero and one. Gain is finite and nonnegative. Empty arrays are supported.

## Run on an NVIDIA GPU

With a CUDA 13-compatible GPU and driver, install the optional toolkit wheels:

```sh
uv sync --locked --extra gpu
uv run --no-sync cuda-examples add --input a.npy --other b.npy --output gpu-sum.npy
```

Without `--simulate`, the command requires CUDA and reports `"backend": "cuda"`.
It never silently selects the CPU. The small examples teach correctness and do not
claim a speedup. See [NVIDIA's requirements](https://nvidia.github.io/numba-cuda/user/installation.html).

## Develop and verify

```sh
uv sync --locked
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy
NUMBA_ENABLE_CUDASIM=1 uv run --no-sync pytest -q
uv run --no-sync python tools/check_governance.py
uv build
```

In PowerShell, set `$env:NUMBA_ENABLE_CUDASIM = '1'` before the pytest command.
For GPU verification, install the `gpu` extra and set that variable to `0`.
The same suite then compiles and executes on the device, including a CUDA CLI test.
CI runs the simulator on Windows/Linux with Python 3.12 and 3.14.

[Architecture, evidence and next milestones](docs/runnable-examples.md).

## Shared memory lab

[Multiply two rectangular matrices](python/matmul/README.md) on a CUDA GPU
or in the CPU simulator. Try dimensions that cross a tile boundary.

## Shared-memory reduction

Run `cuda-examples sum --simulate --input vector.npy --output total.npy`
on a finite float32 vector. Omit `--simulate` for CUDA. Read the sum with
`np.load("total.npy")[0]`. The output has one float64 element, zero for
an empty vector. Blocks of 64 lanes accumulate grid-stride subtotals and
reduce them in shared memory. Further passes combine the partials on the
device. Floating-point order can differ from a serial sum.

## Image histogram

Run `cuda-examples histogram --simulate --input image.npy --output bins.npy`
on a normalized two-dimensional float32 image. The 16 int32 counts span
[0, 1] in steps of 1/16. Interior boundaries enter the higher bin and
1 enters the last bin. Empty images produce 16 zeros. Compare the result
with numpy.histogram using bins=16 and range=(0, 1).

## Tiled transpose

Run `python -m cuda_examples transpose --simulate --input image.npy --output transposed.npy`.
A finite float32 matrix of height H and width W becomes a contiguous W by H
array with the axes exchanged. Use a new output path. Omit `--simulate` for CUDA.
