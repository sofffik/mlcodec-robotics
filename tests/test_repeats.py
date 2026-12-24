"""Stretches that come back exactly are kept once: every value must still come back, in every way of reading, and damage must be seen."""

import numpy as np
import pytest

from mlcodec_robotics import Reader, repeats, write


def simulator(episodes=60, dt=np.float64, seed=0):
    """objects that fall along one path in every episode until the robot touches them, a robot that never repeats itself, a counter"""
    r = np.random.default_rng(seed)
    path = np.cumsum(np.cumsum(r.normal(size=(120, 5)), 0) * 1e-3, 0) + r.normal(size=5)
    state, count, ids = [], [], []
    for e in range(episodes):
        n = int(r.integers(60, 120))
        x = path[:n].copy()
        for c in range(4):  # channel 4 is never touched
            t = int(r.integers(5, n))
            x[t:, c] += np.cumsum(r.normal(size=n - t)) * 1e-2
        robot = np.cumsum(r.normal(size=(n, 2)), 0) * 1e-2
        state.append(np.concatenate([x, robot], 1))
        count.append(np.arange(n))
        ids.append(np.full(n, 3 * e + 1))
    return np.concatenate(state).astype(dt), np.concatenate(count), np.concatenate(ids)


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


@pytest.mark.parametrize("dt", [np.float64, np.float32])
@pytest.mark.parametrize("rows", [4096, 37])
def test_every_way_of_reading(tmp_path, dt, rows):
    x, count, ids = simulator(dt=dt)
    x[100, 0], x[101, 1], x[102, 2] = -0.0, np.nan, np.inf
    f = tmp_path / "a.mrob"
    write(f, {"state": x, "n": count}, ids, max_block_rows=rows)
    assert f.read_bytes()[:8] == b"MROBOT04"
    with Reader(f) as r:
        assert r.verify()
        whole = r.load()
        assert same(whole["state"], x) and same(whole["n"], count)
        assert same(r.load(columns=["state"], threads=1)["state"], x)
        assert same(r.load(columns=["n"])["n"], count)
        back = r.load(episodes=r.episodes[::-1])
        assert same(back["state"], np.concatenate([x[ids == e] for e in r.episodes[::-1]]))
        for e in r.episodes:
            own = x[ids == e]
            assert same(r.episode(e)["state"], own)
            assert same(r.window(e, 3, 41)["state"], own[3:44])
            assert same(r.window(e, 9, 20, ["state"])["state"], own[9:29])


def test_smaller_and_only_where_it_helps(tmp_path, monkeypatch):
    x, _, ids = simulator(60)
    write(tmp_path / "a", {"s": x}, ids)
    monkeypatch.setattr(repeats, "find", lambda *a: None)
    write(tmp_path / "b", {"s": x}, ids)
    assert (tmp_path / "a").stat().st_size < 0.8 * (tmp_path / "b").stat().st_size
    monkeypatch.undo()
    real = np.round(np.cumsum(np.random.default_rng(1).normal(size=(5000, 3)), 0) * 0.1 / 0.088) * 0.088
    write(tmp_path / "c", {"s": real.astype(np.float32)}, np.repeat(np.arange(50), 100))
    assert (tmp_path / "c").read_bytes()[:8] == b"MROBOT03"


def test_damage_is_seen(tmp_path):
    x, _, ids = simulator()
    write(tmp_path / "a", {"s": x}, ids)
    good = (tmp_path / "a").read_bytes()
    r = np.random.default_rng(2)
    for at in r.integers(0, len(good), 300).tolist():
        bad = bytearray(good)
        bad[at] ^= 1 << int(r.integers(8))
        (tmp_path / "b").write_bytes(bad)
        try:
            with Reader(tmp_path / "b") as q:
                got = q.load()["s"]
        except ValueError:
            continue
        assert same(got, x)


def test_bad_lists_are_refused():
    """a list that names rows or places that do not exist, with correct checksums, must not reach the copying"""
    s = np.arange(20) * 0.1
    ok = repeats.Repeats({0: (s, [[(0, 5, 3)], []])})
    assert repeats.Repeats.frombytes(ok.tobytes(), [np.float64], [10, 10]).where[0][1] == [[(0, 5, 3)], []]
    for piece in [(8, 5, 0), (0, 5, 18), (-1, 5, 0), (0, 0, 0), (0, 5, -1)]:
        b = repeats.Repeats({0: (s, [[piece], []])}).tobytes()
        with pytest.raises(ValueError):
            repeats.Repeats.frombytes(b, [np.float64], [10, 10])
    for types, rows in (([np.int64], [10, 10]), ([np.float64], [10]), ([], [10, 10])):
        with pytest.raises(ValueError):
            repeats.Repeats.frombytes(ok.tobytes(), types, rows)
