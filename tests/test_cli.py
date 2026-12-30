import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "cuda_examples", *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


@pytest.mark.parametrize("operation", ["add", "log"])
def test_cli_real_files_and_exclusive_output(tmp_path: Path, operation: str) -> None:
    source, output = tmp_path / "input.npy", tmp_path / "result.npy"
    data: NDArray[np.float32] = np.linspace(0, 1, 15, dtype=np.float32)
    if operation == "log":
        data = data.reshape(3, 5)
    np.save(source, data)
    args = [operation, "--input", str(source), "--output", str(output), "--simulate"]
    if operation == "add":
        args += ["--other", str(source)]
    result = run(*args)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "backend": "simulator",
        "shape": list(data.shape),
    }
    expected = data * 2 if operation == "add" else np.log2(1 + data.astype(np.float64))
    np.testing.assert_allclose(np.load(output), expected, rtol=2e-6, atol=1e-7)
    retained = output.read_bytes()
    assert run(*args).returncode == 2
    assert output.read_bytes() == retained
    np.testing.assert_array_equal(np.load(source), data)


def test_cli_rejects_bad_files_without_creating_output(tmp_path: Path) -> None:
    source, output = tmp_path / "bad.npy", tmp_path / "result.npy"
    for blob in (b"bad", b""):
        source.write_bytes(blob)
        result = run(
            "log", "--input", str(source), "--output", str(output), "--simulate"
        )
        assert result.returncode == 2
        assert not output.exists()


def test_cli_rejects_archive_instead_of_array(tmp_path: Path) -> None:
    source, output = tmp_path / "archive.npz", tmp_path / "result.npy"
    np.savez(source, pixels=np.zeros((2, 2), dtype=np.float32))
    result = run("log", "--input", str(source), "--output", str(output), "--simulate")
    assert result.returncode == 2
    assert "not a .npz archive" in result.stdout
    assert not output.exists()


@pytest.mark.skipif(
    os.environ.get("NUMBA_ENABLE_CUDASIM") == "1", reason="GPU verification only"
)
def test_cli_gpu_is_explicit(tmp_path: Path) -> None:
    source, output = tmp_path / "input.npy", tmp_path / "result.npy"
    np.save(source, np.ones(33, dtype=np.float32))
    result = run(
        "add", "--input", str(source), "--other", str(source), "--output", str(output)
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["backend"] == "cuda"
    np.testing.assert_array_equal(np.load(output), np.full(33, 2, dtype=np.float32))


def test_bounded_npy_loader(tmp_path: Path) -> None:
    from cuda_examples.cli import MAX_ELEMENTS, load_array

    path = tmp_path / "input.npy"
    data = np.asfortranarray(np.arange(6, dtype=np.float32).reshape(2, 3))
    with path.open("wb") as handle:
        np.lib.format.write_array(handle, data, version=(2, 0))
    np.testing.assert_array_equal(load_array(path), data)
    raw = path.read_bytes()
    for payload in (raw[:-1], raw + b"x"):
        path.write_bytes(payload)
        with pytest.raises(ValueError, match="payload"):
            load_array(path)
    for shape in [(MAX_ELEMENTS + 1,), (0, MAX_ELEMENTS + 1), (4097, 4096)]:
        with path.open("wb") as handle:
            np.lib.format.write_array_header_1_0(
                handle,
                {
                    "descr": "<f4",
                    "shape": shape,
                    "fortran_order": False,
                },
            )
        with pytest.raises(ValueError, match="bounded"):
            load_array(path)


def test_cli_sum(tmp_path: Path) -> None:
    source, output = tmp_path / "vector.npy", tmp_path / "total.npy"
    np.save(source, np.arange(70, dtype=np.float32))
    args = ["sum", "--simulate", "--input", str(source), "--output", str(output)]
    assert run(*args, "--other", str(source)).returncode == 2
    assert not output.exists()
    result = run(*args)
    assert result.returncode == 0, result.stderr
    np.testing.assert_array_equal(np.load(output), [2415.0])


def test_cli_histogram(tmp_path: Path) -> None:
    source, output = tmp_path / "image.npy", tmp_path / "bins.npy"
    args = ["histogram", "--simulate", "--input", str(source), "--output", str(output)]
    np.save(source, np.zeros(4, dtype=np.float32))
    assert run(*args).returncode == 2
    assert not output.exists()
    np.save(source, np.array([[0, 0.5, 1]], dtype=np.float32))
    result = run(*args)
    assert result.returncode == 0, result.stderr
    expected = np.zeros(16, dtype=np.int32)
    expected[[0, 8, 15]] = 1
    np.testing.assert_array_equal(np.load(output), expected)


def test_transpose_file_roundtrip(tmp_path: Path) -> None:
    source, output = tmp_path / "in.npy", tmp_path / "out.npy"
    args = ["transpose", "--simulate", "--input", str(source), "--output", str(output)]
    np.save(source, np.ones(2, dtype=np.float32))
    assert run(*args).returncode == 2
    assert not output.exists()
    image = np.asfortranarray(np.arange(34, dtype=np.float32).reshape(2, 17))
    np.save(source, image)
    result = run(*args)
    assert result.returncode == 0, result.stderr
    np.testing.assert_array_equal(np.load(output), image.T)
    assert run(*args).returncode == 2
