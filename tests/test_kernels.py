import numpy as np
import pytest

from cuda_examples.kernels import (
    add_arrays,
    histogram,
    log_contrast,
    sum_vector,
    transpose_image,
)


@pytest.mark.parametrize("size", [0, 1, 31, 32, 33, 257])
def test_vector_grid_stride_and_partial_blocks(size: int) -> None:
    a = np.linspace(-1, 1, size, dtype=np.float32)
    b = np.linspace(2, 3, size, dtype=np.float32)
    expected = a + b
    result = add_arrays(a, b, threads=32, max_blocks=1)
    np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-7)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(a, np.linspace(-1, 1, size, dtype=np.float32))


def test_strided_input_and_no_mutation() -> None:
    base = np.arange(40, dtype=np.float32)
    view = base[::2]
    np.testing.assert_array_equal(add_arrays(view, view), view * 2)
    np.testing.assert_array_equal(base, np.arange(40, dtype=np.float32))


@pytest.mark.parametrize("shape", [(0, 4), (3, 0), (1, 1), (3, 5), (17, 19)])
def test_image_rows_columns_and_partial_tiles(shape: tuple[int, int]) -> None:
    image = np.linspace(0, 1, shape[0] * shape[1], dtype=np.float32).reshape(shape)
    original = image.copy()
    for gain in (0.0, 1.0, 2.0):
        result = log_contrast(image, gain)
        # Independent float64 reference avoids sharing GPU implementation rounding.
        expected = gain * np.log2(1.0 + image.astype(np.float64))
        np.testing.assert_allclose(result, expected, rtol=2e-6, atol=1e-7)
        assert result.shape == shape and result.dtype == np.float32
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("kind", ["shape", "dtype", "rank", "nan", "infinity"])
def test_rejects_invalid_vectors_before_launch(kind: str) -> None:
    a = np.ones(3, dtype=np.float32)
    bad = {
        "shape": np.ones(4, dtype=np.float32),
        "dtype": np.ones(3, dtype=np.float64),
        "rank": np.ones((1, 3), dtype=np.float32),
        "nan": np.array([1, np.nan, 1], dtype=np.float32),
        "infinity": np.array([1, np.inf, 1], dtype=np.float32),
    }[kind]
    with pytest.raises(ValueError):
        add_arrays(a, bad)  # type: ignore[arg-type]  # Deliberately invalid dtype/rank.


@pytest.mark.parametrize(
    "threads,blocks", [(0, 1), (257, 1), (True, 1), (32, 0), (32, 65536)]
)
def test_rejects_invalid_launch_sizes(threads: int, blocks: int) -> None:
    with pytest.raises(ValueError):
        add_arrays(
            np.ones(1, dtype=np.float32),
            np.ones(1, dtype=np.float32),
            threads=threads,
            max_blocks=blocks,
        )


@pytest.mark.parametrize("gain", [-1, float("nan"), float("inf"), 1e100])
def test_rejects_invalid_contrast_gain(gain: float) -> None:
    with pytest.raises(ValueError):
        log_contrast(np.zeros((2, 3), dtype=np.float32), gain)


@pytest.mark.parametrize("pixel", [-0.1, 1.1, float("nan")])
def test_rejects_non_normalized_images(pixel: float) -> None:
    with pytest.raises(ValueError):
        log_contrast(np.array([[pixel]], dtype=np.float32))


def test_reversed_singleton_transfer() -> None:
    value = np.array([1], dtype=np.float32)[::-1]
    assert value.strides[0] < 0
    np.testing.assert_array_equal(add_arrays(value, value), [2])
    np.testing.assert_array_equal(log_contrast(value.reshape(1, 1)[:, ::-1]), [[1]])


@pytest.mark.parametrize("size", [0, 1, 63, 64, 65, 137])
def test_sum_partial_blocks_and_second_pass(size: int) -> None:
    values = np.arange(size, dtype=np.float32)[::-1] - 17
    result = sum_vector(values[::-1])
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, [values.sum(dtype=np.float64)])


def test_sum_invalid_input_and_large_partial() -> None:
    for invalid in (
        np.ones((2, 2), dtype=np.float32),
        np.array([np.nan], dtype=np.float32),
    ):
        with pytest.raises(ValueError):
            sum_vector(invalid)
    large = np.full(2, np.finfo(np.float32).max, dtype=np.float32)
    np.testing.assert_array_equal(sum_vector(large), [large.sum(dtype=np.float64)])


def test_histogram_edges_contention_and_noncontiguous_pixels() -> None:
    edges = np.linspace(0, 1, 17, dtype=np.float32)
    for image in (
        edges[None, ::-1],
        np.full((7, 23), 0.5, dtype=np.float32),
        np.zeros((0, 3), dtype=np.float32),
    ):
        before = image.copy()
        counts = histogram(image)
        expected, _ = np.histogram(image, bins=16, range=(0, 1))
        np.testing.assert_array_equal(counts, expected)
        assert counts.dtype == np.int32 and int(counts.sum()) == image.size
        np.testing.assert_array_equal(image, before)
    for bad in (-0.01, 1.1, np.nan, np.inf):
        with pytest.raises(ValueError):
            histogram(np.array([[bad]], dtype=np.float32))


@pytest.mark.parametrize("shape", [(0, 9), (7, 0), (1, 1), (16, 16), (17, 19)])
def test_transpose_strided_tiles(shape: tuple[int, int]) -> None:
    image = np.arange(shape[0] * shape[1], dtype=np.float32).reshape(shape)[:, ::-1]
    expected = image.T.copy()
    result = transpose_image(image)
    assert result.flags.c_contiguous
    assert result.dtype == image.dtype
    np.testing.assert_array_equal(result, expected)
    assert not np.shares_memory(result, image)


def test_transpose_rejects_nonfinite_pixels() -> None:
    with pytest.raises(ValueError, match="finite"):
        transpose_image(np.array([[np.inf]], dtype=np.float32))
