import pickle
import threading

import numpy as np
import pytest

from mlcodec_robotics.container import Reader, write

DTYPES = ["float32", "float64", "int64", "uint64", "bool", "int8", "int16", "int32", "uint8", "uint16", "uint32"]
LENGTHS = [1, 130, 1, 57, 200, 2]


def make(seed=0, lengths=LENGTHS):
    r = np.random.default_rng(seed)
    T = sum(lengths)
    ids = np.repeat(np.arange(len(lengths)) * 3 + 5, lengths)
    walk = np.cumsum(r.normal(size=(T, 3)), 0).astype(np.float32)
    walk[::41, 0] = np.nan
    walk[3::53, 1] = np.inf
    walk[5::59, 2] = -0.0
    cols = {"state": walk, "action": (walk * 0.5).astype(np.float32)}
    for d in DTYPES:
        if d.startswith("float"):
            a = r.normal(size=T).astype(d)
        elif d == "bool":
            a = r.integers(0, 2, T).astype(bool)
        else:
            i = np.iinfo(d)
            a = r.integers(i.min, i.max, T, dtype=d, endpoint=True)
            a[:2] = i.min, i.max
        cols["c_" + d] = a
    cols["wide_u16"] = r.integers(0, 50, (T, 2)).astype(np.uint16)
    cols["one_wide"] = r.normal(size=(T, 1))
    return cols, ids


def same(got, want):
    assert list(got) == list(want)
    for k in want:
        assert got[k].dtype == want[k].dtype and got[k].shape == want[k].shape, k
        assert got[k].tobytes() == want[k].tobytes(), k


def cut(cols, ids, ep, a=0, n=None, names=None):
    i = np.flatnonzero(ids == ep)[a:][:n]
    return {k: cols[k][i] for k in (names or cols)}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    cols, ids = make()
    path = tmp_path_factory.mktemp("mrob") / "a.mrob"
    write(path, cols, ids, max_block_rows=64, meta={"note": "x"})
    return path, cols, ids


def test_episodes_and_random_windows(data):
    path, cols, ids = data
    with Reader(path) as r:
        assert r.episodes == [5, 8, 11, 14, 17, 20] and [r.length(e) for e in r.episodes] == LENGTHS
        assert r.columns == list(cols) and r.rows == len(ids) and r.meta == {"note": "x"} and r.verify()
        for e in r.episodes:
            same(r.episode(e), cut(cols, ids, e))
        g = np.random.default_rng(1)
        names = list(cols)
        for i in range(150):
            e = r.episodes[g.integers(len(r.episodes))]
            n = r.length(e)
            a = int(g.integers(n + 1))
            m = int(g.integers(n - a + 1))
            pick = None if i % 2 else [names[j] for j in g.choice(len(names), g.integers(1, 4), replace=False)]
            same(r.window(e, a, m, pick), cut(cols, ids, e, a, m, pick))
        same(r.window(8, 60, 10, ["state"]), cut(cols, ids, 8, 60, 10, ["state"]))
        same(r.window(8, 0, 5, ["one_wide"], check=False), cut(cols, ids, 8, 0, 5, ["one_wide"]))
        for bad in [(8, -1, 2), (8, 129, 2), (8, 0, 131)]:
            with pytest.raises(IndexError):
                r.window(*bad)
        with pytest.raises(KeyError):
            r.episode(6)
        with pytest.raises(KeyError):
            r.episode(5, ["nope"])
    with pytest.raises(ValueError):
        r.episode(8)


def test_single_row_episodes_only(tmp_path):
    cols, ids = make(lengths=[1] * 7)
    write(tmp_path / "a.mrob", cols, ids)
    with Reader(tmp_path / "a.mrob") as r:
        for e in r.episodes:
            same(r.episode(e), cut(cols, ids, e))


def test_one_row_and_no_rows(tmp_path):
    write(tmp_path / "a.mrob", {"x": np.array([1.5], np.float32)}, [7])
    with Reader(tmp_path / "a.mrob") as r:
        assert r.episode(7)["x"].tolist() == [1.5]
    write(tmp_path / "b.mrob", {"x": np.zeros((0, 2))}, np.zeros(0, np.int64))
    with Reader(tmp_path / "b.mrob") as r:
        assert r.episodes == [] and r.rows == 0 and r.verify()


def test_bad_input(tmp_path):
    p = tmp_path / "a.mrob"
    with pytest.raises(ValueError, match="contiguous"):
        write(p, {"x": np.zeros(3)}, [0, 1, 0])
    with pytest.raises(TypeError, match="half"):
        write(p, {"half": np.zeros(3, np.float16)}, [0, 0, 0])
    with pytest.raises(ValueError):
        write(p, {"x": np.zeros(2)}, [0, 0, 0])
    assert not p.exists()


def test_truncated_and_extended(data, tmp_path):
    blob = data[0].read_bytes()
    p = tmp_path / "t.mrob"
    for n in sorted({*range(0, 60), *range(60, len(blob), max(1, len(blob) // 80)), len(blob) - 1}):
        p.write_bytes(blob[:n])
        with pytest.raises(ValueError):
            Reader(p)
    p.write_bytes(blob + b"\0")
    with pytest.raises(ValueError):
        Reader(p)


def test_byte_flips(data, tmp_path):
    path, cols, ids = data
    blob = path.read_bytes()
    p = tmp_path / "f.mrob"
    g = np.random.default_rng(2)
    caught = 0
    want = {e: cut(cols, ids, e) for e in np.unique(ids).tolist()}
    for i in range(200):
        d = bytearray(blob)
        d[g.integers(len(d))] ^= int(g.integers(1, 256))
        p.write_bytes(bytes(d))
        try:
            with Reader(p) as r:
                for e in r.episodes:
                    same(r.episode(e), want[e])
        except ValueError:
            caught += 1
        if i % 4 == 0:  # without checks: a ValueError or data, never a crash
            try:
                with Reader(p, check=False) as r:
                    for e in r.episodes:
                        r.episode(e)
            except ValueError:
                pass
    assert caught > 150


def test_pickle_and_threads(data):
    path, cols, ids = data
    with Reader(path) as r:
        with pickle.loads(pickle.dumps(r)) as q:
            same(q.episode(17), cut(cols, ids, 17))
        errors = []

        def work():
            try:
                for _ in range(10):
                    for e in r.episodes:
                        same(r.episode(e), cut(cols, ids, e))
            except Exception as ex:
                errors.append(ex)

        ts = [threading.Thread(target=work) for _ in range(3)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        assert not errors


def test_float64_columns_that_hold_float32_numbers(tmp_path):
    r = np.random.default_rng(3)
    ids = np.repeat(np.arange(4), 150)
    w = np.cumsum(r.normal(size=(600, 3)), 0)
    cols = {
        "a": w.astype("f4").astype("f8"),
        "b": w,
        "c": w[:, 0].astype("f4"),
        "zero": np.zeros(600),
        "d": w[:, 1].astype("f4").astype("f8"),
    }
    p = tmp_path / "x.mrob"
    write(p, cols, ids)
    with Reader(p) as f:
        for only in (None, ["a"], ["d", "a"]):
            for e in f.episodes:
                for k, v in f.episode(e, only).items():
                    assert v.dtype == cols[k].dtype and v.tobytes() == cols[k][ids == e].tobytes()
