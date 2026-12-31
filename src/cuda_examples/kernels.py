"""Grid-stride addition and normalized-image log contrast from notebook part one."""

import math
from typing import no_type_check

import numpy as np
from numba import cuda, float32, float64, int32
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]


@cuda.jit
@no_type_check  # CUDA intrinsics are typed by the device compiler, not mypy.
def _add(a, b, out):
    for i in range(cuda.grid(1), a.size, cuda.gridsize(1)):
        out[i] = a[i] + b[i]


@cuda.jit
@no_type_check  # CUDA intrinsics are typed by the device compiler, not mypy.
def _log_contrast(image, gain, out):
    column, row = cuda.grid(2)
    if row < image.shape[0] and column < image.shape[1]:
        out[row, column] = gain * math.log1p(image[row, column]) / math.log(2.0)


def _input(array: FloatArray, dimensions: int) -> FloatArray:
    if (
        not isinstance(array, np.ndarray)
        or array.dtype != np.float32
        or array.ndim != dimensions
    ):
        raise ValueError(f"expected a {dimensions}D float32 array")
    if not np.isfinite(array).all():
        raise ValueError("inputs must contain finite values")
    # A singleton view can be C-contiguous with a negative stride.
    return array.copy(order="C")


def add_arrays(
    a: FloatArray, b: FloatArray, *, threads: int = 128, max_blocks: int = 32
) -> FloatArray:
    """Add vectors using grid-stride traversal, including partial and empty grids."""
    a, b = _input(a, 1), _input(b, 1)
    if a.shape != b.shape:
        raise ValueError("vector shapes must match")
    if type(threads) is not int or not 1 <= threads <= 256:
        raise ValueError("threads must be an integer between 1 and 256")
    if type(max_blocks) is not int or not 1 <= max_blocks <= 65535:
        raise ValueError("max_blocks must be an integer between 1 and 65535")
    if not a.size:
        return np.empty_like(a)
    device_a, device_b = cuda.to_device(a), cuda.to_device(b)
    output = cuda.device_array_like(device_a)
    blocks = min(max_blocks, (a.size + threads - 1) // threads)
    _add[blocks, threads](device_a, device_b, output)
    # The synchronous copy also surfaces device execution failures to the caller.
    return output.copy_to_host()


def log_contrast(image: FloatArray, gain: float = 1.0) -> FloatArray:
    """Apply gain * log2(1 + pixel) to a normalized grayscale float32 image."""
    image = _input(image, 2)
    if np.any(image < 0) or np.any(image > 1):
        raise ValueError("image values must be between zero and one")
    if not math.isfinite(gain) or not 0 <= gain <= float(np.finfo(np.float32).max):
        raise ValueError(
            "gain must be finite, nonnegative and representable as float32"
        )
    if not image.size:
        return np.empty_like(image)
    device_image = cuda.to_device(image)
    output = cuda.device_array_like(device_image)
    blocks = ((image.shape[1] + 7) // 8, (image.shape[0] + 7) // 8)
    _log_contrast[blocks, (8, 8)](device_image, np.float32(gain), output)
    return output.copy_to_host()


@cuda.jit
@no_type_check
def _sum_blocks(values, partials):
    scratch = cuda.shared.array(64, dtype=float64)
    lane = cuda.threadIdx.x
    total = 0.0
    for i in range(cuda.grid(1), values.size, cuda.gridsize(1)):
        total += values[i]
    # Even idle lanes must reach every barrier on the final partial block.
    scratch[lane] = total
    cuda.syncthreads()
    stride = 32
    while stride:
        if lane < stride:
            scratch[lane] += scratch[lane + stride]
        cuda.syncthreads()
        stride //= 2
    if lane == 0:
        partials[cuda.blockIdx.x] = scratch[0]


def sum_vector(values: FloatArray) -> NDArray[np.float64]:
    """Reduce a float32 vector to a one-element float64 array on the device."""
    data = _input(values, 1)
    if not data.size:
        return np.zeros(1, dtype=np.float64)
    current = cuda.to_device(data)
    while True:
        blocks = min(256, (current.size + 63) // 64)
        partials = cuda.device_array(blocks, dtype=np.float64)
        _sum_blocks[blocks, 64](current, partials)
        if blocks == 1:
            return partials.copy_to_host()
        current = partials


@cuda.jit
@no_type_check
def _histogram(pixels, counts):
    bins = cuda.shared.array(16, dtype=int32)
    lane = cuda.threadIdx.x
    if lane < 16:
        bins[lane] = 0
    cuda.syncthreads()
    for i in range(cuda.grid(1), pixels.size, cuda.gridsize(1)):
        bucket = min(15, int(pixels[i] * 16))
        cuda.atomic.add(bins, bucket, 1)
    cuda.syncthreads()
    if lane < 16 and bins[lane]:
        cuda.atomic.add(counts, lane, bins[lane])


def histogram(image: FloatArray) -> NDArray[np.int32]:
    """Count normalized image intensities in 16 equal bins, including 1 in the last."""
    if isinstance(image, np.ndarray) and image.size > np.iinfo(np.int32).max:
        raise ValueError("image exceeds histogram counter capacity")
    pixels = _input(image, 2).reshape(-1)
    if np.any(pixels < 0) or np.any(pixels > 1):
        raise ValueError("histogram expects normalized pixels")
    counts = np.zeros(16, dtype=np.int32)
    if not pixels.size:
        return counts
    output = cuda.to_device(counts)
    blocks = min(256, (pixels.size + 63) // 64)
    _histogram[blocks, 64](cuda.to_device(pixels), output)
    return output.copy_to_host()


@cuda.jit
@no_type_check
def _transpose(image, output):
    tile = cuda.shared.array((16, 17), dtype=float32)
    x, y = cuda.threadIdx.x, cuda.threadIdx.y
    # Grid-stride over tiles so a very tall image also fits the grid.
    across = (image.shape[1] + 15) // 16
    tiles = ((image.shape[0] + 15) // 16) * across
    for index in range(cuda.blockIdx.x, tiles, cuda.gridDim.x):
        row, col = (index // across) * 16, (index % across) * 16
        if row + y < image.shape[0] and col + x < image.shape[1]:
            tile[y, x] = image[row + y, col + x]
        cuda.syncthreads()
        if col + y < image.shape[1] and row + x < image.shape[0]:
            output[col + y, row + x] = tile[x, y]
        cuda.syncthreads()


def transpose_image(image: FloatArray) -> FloatArray:
    """Materialize a transposed float32 image through padded shared tiles."""
    data = _input(image, 2)
    rows, cols = data.shape
    result = np.empty((cols, rows), dtype=np.float32)
    if data.size:
        device_result = cuda.device_array_like(result)
        tiles = ((rows + 15) // 16) * ((cols + 15) // 16)
        _transpose[min(tiles, 4096), (16, 16)](cuda.to_device(data), device_result)
        device_result.copy_to_host(result)
    return result
