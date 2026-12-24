"""float32 readings that were changed to another unit in float64: the constant is found, every bit comes back"""

import math

import numpy as np
import pytest

from mlcodec_robotics import Reader, units, write
from mlcodec_robotics.codec import Model, train


def reading(n=6000, seed=0, channels=3):
    r = np.random.default_rng(seed)
    return (np.cumsum(r.normal(size=(n, channels)), 0) * 0.37 + r.normal(size=(n, channels))).astype(np.float32)


@pytest.mark.parametrize("c", [2 * math.pi / 60, math.pi / 180, 9.80665, 0.0254, 1 / 3, 1e-9, -4.4482216, 1e20])
def test_constant_is_found(c):
    x = reading()[:, 0].astype(np.float64) * c
    d = units.find(x)
    assert d is not None
    assert np.array_equal((x / d).astype(np.float32).astype(np.float64) * d, x)


def test_nothing_is_found_where_nothing_is():
    r = np.random.default_rng(1)
    x = reading()[:, 0].astype(np.float64) * 0.1
    for y in (
        r.normal(size=5000),
        np.cumsum(r.normal(size=5000)),
        np.zeros(500),
        np.full(500, 0.1),
        x[:20],
        np.r_[x, np.nan],
        np.r_[x, 0.123456789],
    ):
        assert units.find(y) is None


def test_file(tmp_path):
    f32 = reading()
    f32[5, 0], f32[6, 0] = 0.0, -0.0
    x = np.c_[f32.astype(np.float64) * (2 * math.pi / 60), f32[:, :1].astype(np.float64)]
    ids = np.repeat(np.arange(60), 100)
    write(tmp_path / "a", {"v": x, "f": f32}, ids)
    assert (tmp_path / "a").read_bytes()[:8] == b"MROBOT04" and (tmp_path / "a").stat().st_size < 0.6 * x.nbytes
    with Reader(tmp_path / "a") as r:
        assert r.verify()
        for got in (r.load(), r.load(threads=1), r.load(episodes=[7]), r.window(7, 10, 50), r.episode(3)):
            assert got["v"].dtype == np.float64
        assert (
            r.load()["v"].tobytes() == x.tobytes()
            and r.load(episodes=[7, 3])["v"].tobytes() == np.r_[x[700:800], x[300:400]].tobytes()
        )
        assert r.window(7, 10, 50)["v"].tobytes() == x[710:760].tobytes()


def test_every_decoder_and_a_value_that_does_not_fit():
    x = [c.astype(np.float64) * (math.pi / 180) for c in reading(4000).T]
    e = np.arange(0, 4001, 100)
    m = Model.frombytes(train(x, e).tobytes())
    assert all(c.wide not in (0, 1) for c in m.ch)
    blobs = [m.encode([c[a:b] for c in x]) for a, b in zip(e[:-1], e[1:])]
    size = np.array([len(b) for b in blobs])
    for force in (0, 1, 2):
        out = [np.empty(4000) for _ in x]
        ok, _ = m.decode_many(
            b"".join(blobs), np.r_[0, np.cumsum(size)[:-1]], size, np.diff(e), e[:-1], out, force=force
        )
        assert ok.all() and all(a.tobytes() == b.tobytes() for a, b in zip(out, x))
    y = [c[:100].copy() for c in x]
    y[1][3] = np.nextafter(y[1][3], 9)
    assert m.fits([c[:100] for c in x]) and not m.fits(y)
    with pytest.raises(ValueError):
        m.encode(y)
