"""Shared-memory CUDA matrix product with checked edge tiles."""

import argparse
import io
import math
from pathlib import Path
from typing import no_type_check

import numpy as np
from numba import cuda, float32
from numpy.typing import NDArray

TILE = 8
MAX_DIM = 1024
Matrix = NDArray[np.float32]


@cuda.jit
@no_type_check
def _product(a, b, out):
    x, y = cuda.threadIdx.x, cuda.threadIdx.y
    col, row = cuda.grid(2)
    left = cuda.shared.array((TILE, TILE), dtype=float32)
    right = cuda.shared.array((TILE, TILE), dtype=float32)
    total = float32(0)
    for start in range(0, a.shape[1], TILE):
        # Partial blocks must still participate in both barriers.
        left[y, x] = 0
        right[y, x] = 0
        if row < a.shape[0] and start + x < a.shape[1]:
            left[y, x] = a[row, start + x]
        if col < b.shape[1] and start + y < b.shape[0]:
            right[y, x] = b[start + y, col]
        cuda.syncthreads()
        for k in range(TILE):
            total += left[y, k] * right[k, x]
        cuda.syncthreads()
    if row < out.shape[0] and col < out.shape[1]:
        out[row, col] = total


def multiply(a: Matrix, b: Matrix) -> Matrix:
    for m in (a, b):
        if (
            m.ndim != 2
            or m.dtype != np.float32
            or not 1 <= min(m.shape) <= max(m.shape) <= MAX_DIM
        ):
            raise ValueError("expected nonempty float32 matrices up to 1024 x 1024")
        if not np.isfinite(m).all():
            raise ValueError("nonfinite matrix")
    if a.shape[1] != b.shape[0]:
        raise ValueError("inner dimensions differ")
    shape = a.shape[0], b.shape[1]
    out = cuda.device_array(shape, dtype=np.float32)
    blocks = tuple(math.ceil(n / TILE) for n in reversed(shape))
    # Even a C-contiguous singleton can retain a negative stride.
    _product[blocks, (TILE, TILE)](
        cuda.to_device(a.copy(order="C")),
        cuda.to_device(b.copy(order="C")),
        out,
    )
    result = out.copy_to_host()
    if not np.isfinite(result).all():
        raise ValueError("product overflow")
    return result


def load(path: Path) -> Matrix:
    limit = 4 * MAX_DIM**2 + 16384
    with path.open("rb") as source:
        data = source.read(limit + 1)
    if len(data) > limit:
        raise ValueError("file too large")
    stream = io.BytesIO(data)
    if np.lib.format.read_magic(stream) != (1, 0):
        raise ValueError("expected NPY version 1")
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    if (
        len(shape) != 2
        or any(n < 1 or n > MAX_DIM for n in shape)
        or dtype != np.float32
    ):
        raise ValueError("invalid matrix header")
    if len(data) - stream.tell() != math.prod(shape) * 4:
        raise ValueError("payload length differs from shape")
    return np.frombuffer(data, dtype=np.float32, offset=stream.tell()).reshape(
        shape, order="F" if fortran else "C"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        result = multiply(load(args.left), load(args.right))
        with args.output.open("xb") as stream:
            np.save(stream, result, allow_pickle=False)
    except (OSError, ValueError, EOFError, UnicodeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
