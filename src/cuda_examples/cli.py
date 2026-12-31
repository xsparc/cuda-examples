"""Run a real .npy input through an explicitly selected GPU or simulator backend."""

import argparse
import io
import json
import math
import os
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

MAX_ELEMENTS = 16_777_216


def load_array(path: Path) -> NDArray[np.float32]:
    limit = 4 * MAX_ELEMENTS + 16384
    with path.open("rb") as source:
        data = source.read(limit + 1)
    if len(data) > limit:
        raise ValueError("array file exceeds input budget")
    if data.startswith(b"PK"):
        raise ValueError("expected one .npy array, not a .npz archive")
    stream = io.BytesIO(data)
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError("expected NPY version 1 or 2")
    if (
        dtype != np.float32
        or len(shape) not in (1, 2)
        or any(type(d) is not int or not 0 <= d <= MAX_ELEMENTS for d in shape)
        or math.prod(shape) > MAX_ELEMENTS
    ):
        raise ValueError("expected a bounded float32 vector or image")
    if len(data) - stream.tell() != 4 * math.prod(shape):
        raise ValueError("array payload size differs from header")
    return np.frombuffer(data, dtype=np.float32, offset=stream.tell()).reshape(
        shape, order="F" if fortran else "C"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation", choices=["add", "log", "sum", "histogram", "transpose"]
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--other", type=Path, help="second vector for add")
    parser.add_argument("--output", type=Path, required=True, help="new .npy file")
    parser.add_argument("--gain", type=float, default=1.0, help="log contrast gain")
    parser.add_argument(
        "--simulate", action="store_true", help="run the CPU CUDA simulator"
    )
    args = parser.parse_args()
    if (args.operation == "add") != (args.other is not None):
        parser.error("only add accepts and requires --other")
    # Set the backend before importing numba. Never silently fall back from GPU.
    os.environ["NUMBA_ENABLE_CUDASIM"] = "1" if args.simulate else "0"
    from numba import cuda

    from .kernels import (
        add_arrays,
        histogram,
        log_contrast,
        sum_vector,
        transpose_image,
    )

    try:
        if not cuda.is_available():
            raise ValueError(
                "CUDA unavailable; install the GPU extra/driver or use --simulate"
            )
        if args.output.exists():
            raise ValueError("output already exists")
        data = load_array(args.input)
        result: NDArray[np.float32] | NDArray[np.float64] | NDArray[np.int32]
        if args.operation == "transpose":
            result = transpose_image(data)
        elif args.operation == "histogram":
            result = histogram(data)
        elif args.operation == "sum":
            result = sum_vector(data)
        elif args.operation == "add":
            result = add_arrays(data, load_array(args.other))
        else:
            result = log_contrast(data, args.gain)
        with args.output.open("xb") as stream:
            np.save(stream, result, allow_pickle=False)
    except (OSError, EOFError, ValueError, TypeError) as exc:
        print(f"cuda-examples: {exc}")
        return 2
    print(
        json.dumps(
            {"backend": "simulator" if args.simulate else "cuda", "shape": result.shape}
        )
    )
    return 0
