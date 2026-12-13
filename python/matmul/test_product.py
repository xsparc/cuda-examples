from pathlib import Path

import numpy as np
import pytest
from product import main, multiply


@pytest.mark.parametrize(
    "m,k,n", [(1, 1, 1), (8, 8, 8), (9, 17, 11), (2, 13, 4), (17, 3, 9)]
)
def test_product(m: int, k: int, n: int) -> None:
    rng = np.random.default_rng(81)
    a = rng.normal(size=(k, m)).astype("f4").T
    b = rng.normal(size=(k, n)).astype("f4")[:, ::-1]
    result = multiply(a, b)
    assert result.shape == (m, n) and result.dtype == np.float32
    np.testing.assert_allclose(result, a @ b, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((0, 2), "f4"),
        np.ones((1, 3), "f4"),
        np.ones((1025, 2), "f4"),
        np.zeros((2, 2)),
        np.array([1], "f4"),
        np.full((1, 2), np.inf, "f4"),
        np.full((1, 2), np.nan, "f4"),
    ],
)
def test_invalid(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        multiply(bad, np.eye(2, dtype="f4"))


def test_file_roundtrip(tmp_path: Path) -> None:
    a, b, out = (tmp_path / f"{name}.npy" for name in "abc")
    args = [str(a), str(b), str(out)]
    x = np.arange(12, dtype="f4").reshape((3, 4)).T
    y = np.ones((3, 2), "f4")
    np.save(a, x)
    np.save(b, y)
    assert main(args) == 0
    np.testing.assert_array_equal(np.load(out, allow_pickle=False), x @ y)
    original = out.read_bytes()
    with pytest.raises(SystemExit, match="2"):
        main(args)
    assert out.read_bytes() == original
    for payload in (b"bad", a.read_bytes()[:-1], a.read_bytes() + b"x"):
        a.write_bytes(payload)
        with pytest.raises(SystemExit, match="2"):
            main([*args[:2], str(tmp_path / "never.npy")])
        assert not (tmp_path / "never.npy").exists()
