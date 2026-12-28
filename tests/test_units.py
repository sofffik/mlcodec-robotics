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


def test_missing_values_do_not_hide_the_constant(tmp_path):
    x = reading()[:, 0].astype(np.float64) * 0.0254
    x[[0, 7, 4000]] = [np.nan, np.inf, -np.inf]
    x[2000:2300] = np.nan
    assert units.find(x) is not None
    ids = np.repeat(np.arange(20), 300)
    write(tmp_path / "a", {"v": x}, ids)
    with Reader(tmp_path / "a") as r:
        assert r._again is None and r._model.ch[0].wide not in (0, 1) and r.verify()
        assert r.load()["v"].tobytes() == x.tobytes() and r.window(6, 190, 20)["v"].tobytes() == x[1990:2010].tobytes()


def test_readings_at_the_end_of_the_range_of_float32(tmp_path):
    """a filter that comes to rest: its last values are the smallest that 32 bits can hold"""
    f = np.r_[reading()[:, 0], np.float32(1e-3) * np.float32(0.9) ** np.arange(900, dtype=np.float32)]
    assert 0 < f[-1] < 2.0**-126
    for c in (2 * math.pi / 15, 1e-3, 700.7, -0.1):
        x = f.astype(np.float64) * c
        d = units.find(x)
        assert d is not None and ((x / d).astype(np.float32).astype(np.float64) * d).tobytes() == x.tobytes()
    write(tmp_path / "a", {"v": x}, np.arange(len(x)) // 300)
    with Reader(tmp_path / "a") as r:
        assert r._again is None and r._model.ch[0].wide not in (0, 1)
        assert r.verify() and r.load()["v"].tobytes() == x.tobytes()
    assert units.find(np.r_[x, 1e-300]) is None and units.exceptions(np.r_[x, 1e-300]).tolist() == [len(x)]


def test_nothing_is_found_where_nothing_is():
    r = np.random.default_rng(1)
    x = reading()[:, 0].astype(np.float64) * 0.1
    for y in (
        r.normal(size=5000),
        np.cumsum(r.normal(size=5000)),
        np.zeros(500),
        np.full(500, 0.1),
        x[:20],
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


def test_exceptions_in_a_file(tmp_path):
    """values of another origin, marked missing values and values off by one bit: at the edges of blocks and in runs"""
    x = reading(6000, channels=2).astype(np.float64) * (math.pi / 180)
    x[1, 0] = -0.0
    x[[0, 99, 100, 5999], 0] = [np.inf, -np.inf, np.nan, 9.123456789]
    x[2000:2150, 0] = -9999.1  # a gap longer than a block
    x.view(np.uint64)[100, 0] = 0x7FF8000000001234  # the payload of a missing value comes back too
    x[3000, 1] = np.nextafter(x[3000, 1], 9)
    before, ids = x.tobytes(), np.repeat(np.arange(10), 600)
    write(tmp_path / "a", {"v": x, "i": ids}, ids, max_block_rows=100)
    assert x.tobytes() == before
    with Reader(tmp_path / "a") as r:
        assert sorted(r._again.where) == [0, 1] and all(c.wide not in (0, 1) for c in r._model.ch[:2])
        assert sum(map(len, r._again.where[0][1])) < 10  # neighbours are one piece
        assert r.verify()
        for n in (1, 2):
            assert r.load(threads=n)["v"].tobytes() == before
        assert r.window(0, 95, 12, columns=["v"])["v"].tobytes() == x[95:107].tobytes()
        assert r.window(3, 199, 152)["v"].tobytes() == x[1999:2151].tobytes()
        some = r.load(episodes=[9, 5, 0], columns=["v"])["v"]
        assert some.tobytes() == np.r_[x[5400:], x[3000:3600], x[:600]].tobytes()


@pytest.mark.parametrize("share", [0.0001, 0.02, 0.08])
def test_exceptions_save_space(tmp_path, monkeypatch, share):
    r = np.random.default_rng(3)
    x = reading(10000)[:, 0].astype(np.float64) * (math.pi / 180)
    bad = np.sort(r.choice(len(x), int(share * len(x)), replace=False))
    x[bad] = r.normal(size=len(bad))
    ids = np.arange(len(x)) // 1000
    assert units.exceptions(x).tolist() == bad.tolist()
    write(tmp_path / "a", {"v": x}, ids)
    monkeypatch.setattr(units, "exceptions", lambda x: None)
    write(tmp_path / "b", {"v": x}, ids)
    assert (tmp_path / "a").stat().st_size < 0.9 * (tmp_path / "b").stat().st_size
    with Reader(tmp_path / "a") as f:
        assert f.load()["v"].tobytes() == x.tobytes()


def test_exceptions_beside_repeated_paths(tmp_path):
    """one channel of each kind: both use the same table of the file"""
    path = np.cumsum(np.random.default_rng(5).normal(size=300))
    x = reading(6000, channels=1)[:, 0].astype(np.float64) * 0.0254
    x[[7, 4000]] = 0.123456789
    ids = np.repeat(np.arange(20), 300)
    write(tmp_path / "a", {"object": np.tile(path, 20), "v": x}, ids)
    with Reader(tmp_path / "a") as r:
        assert len(r._again.where) == 2 and r.verify()
        got = r.load()
        assert got["v"].tobytes() == x.tobytes() and got["object"].tobytes() == np.tile(path, 20).tobytes()


def test_no_exceptions_where_there_is_no_unit():
    x = reading()[:, 0].astype(np.float64) * 0.1
    assert units.exceptions(x) is None  # nothing is wrong
    assert units.exceptions(np.random.default_rng(1).normal(size=5000)) is None
    assert units.exceptions(x[:50]) is None
    x[::4] = np.random.default_rng(2).normal(size=len(x[::4]))
    assert units.exceptions(x) is None  # too many
