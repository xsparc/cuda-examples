"""Run a real .npy input through an explicitly selected GPU or simulator backend."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def load_array(path: Path) -> NDArray[np.float32]:
    data = np.load(path, allow_pickle=False)
    if isinstance(data, np.lib.npyio.NpzFile):
        data.close()
        raise ValueError("expected one .npy array, not a .npz archive")
    if not isinstance(data, np.ndarray) or data.dtype != np.float32:
        raise ValueError("expected a float32 .npy array")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["add", "log"])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--other", type=Path, help="second vector for add")
    parser.add_argument("--output", type=Path, required=True, help="new .npy file")
    parser.add_argument("--gain", type=float, default=1.0, help="log contrast gain")
    parser.add_argument(
        "--simulate", action="store_true", help="run the CPU CUDA simulator"
    )
    args = parser.parse_args()
    if (args.operation == "add") != (args.other is not None):
        parser.error("add requires --other; log does not accept --other")
    # Set the backend before importing numba. Never silently fall back from GPU.
    os.environ["NUMBA_ENABLE_CUDASIM"] = "1" if args.simulate else "0"
    from numba import cuda

    from .kernels import add_arrays, log_contrast

    try:
        if not cuda.is_available():
            raise ValueError(
                "CUDA unavailable; install the GPU extra/driver or use --simulate"
            )
        if args.output.exists():
            raise ValueError("output already exists")
        data = load_array(args.input)
        result = (
            add_arrays(data, load_array(args.other))
            if args.operation == "add"
            else log_contrast(data, args.gain)
        )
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
