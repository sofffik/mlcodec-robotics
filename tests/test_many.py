"""Many blocks at once must give what one block at a time gives, on every instruction set this processor has."""

import numpy as np
import pytest

from mlcodec_robotics import codec
from mlcodec_robotics.container import Reader, write


def data(seed, lengths, K):
    """channels of every kind the coder knows: grid, even and uneven tables, float and integer bits, constants, copies, computed signals"""
    r = np.random.default_rng(seed)
    T = int(np.sum(lengths))
    w = lambda s: np.cumsum(r.normal(0, s, T))
    X = []
    for k in range(K):
        q = (k + seed) % 12
        if q == 0:
            x = (np.round(w(3)) * 0.0015339807878856412).astype(np.float32)
        elif q == 1:
            x = np.round(200 * np.sin(w(0.02))).astype(np.int64)
        elif q == 2:
            x = (np.round(100 * np.sin(w(0.02))) ** 3).astype(np.float32)
        elif q == 3:
            x = np.sin(w(0.02)).astype(np.float32)
            x[::97] = np.nan
            x[5::101] = np.inf
            x[7::89] = -0.0
        elif q == 4:
            x = np.sin(w(0.02))
            x[::113] = -np.inf
            x[3::71] = 5e-324
        elif q == 5:
            x = np.cumsum(r.integers(0, 1 << 20, T)).astype(np.int64)
        elif q == 6:
            x = np.full(T, 3.25, np.float32)
        elif q == 7:
            x = r.integers(-(2**63), 2**63 - 1, T)
        elif q == 8:
            x = np.arange(T) / 30.0
        elif q == 9:
            x = X[-1].copy() if X else np.zeros(T)
        elif q == 10:
            x = np.sin(w(0.02)).astype(np.float32).astype(np.float64)  # float64 that holds float32 numbers
        else:
            x = r.normal(size=T).astype(np.float32) * np.float32(1e38)
        X.append(x)
    return X


LEN = {
    "short": lambda r: r.integers(1, 64, 45),
    "mixed": lambda r: r.integers(1, 1500, 40),
    "chunks": lambda r: r.choice([63, 64, 65, 511, 512, 513, 640, 71], 35),
    "equal": lambda r: np.full(19, 300),
    "few": lambda r: r.integers(100, 900, 2),
}


@pytest.mark.parametrize("kind", LEN)
@pytest.mark.parametrize("K", [1, 3, 7, 24])
def test_same_as_one_by_one(kind, K):
    seed = K * 7 + len(kind)
    r = np.random.default_rng(seed)
    T = LEN[kind](r).astype(np.int64)
    X = data(seed, T, K)
    E = np.r_[0, np.cumsum(T)]
    m = codec.train(X, E, sample_rows=4000)
    blobs = [m.encode([x[a:b] for x in X]) for a, b in zip(E, E[1:])]
    size = np.array([len(b) for b in blobs])
    at = np.r_[0, np.cumsum(size)][:-1]
    blob = b"".join(blobs)
    from zlib import crc32

    for force in (0, 1, 2):
        for last in {K, max(1, K // 2)}:
            out = [np.zeros(E[-1], x.dtype) for x in X[:last]]
            ok, crc = m.decode_many(blob, at, size, T, E[:-1], out, force=force, threads=2)
            assert ok.all() and all(a.tobytes() == b.tobytes() for a, b in zip(out, X)), (force, last)
            assert crc.tolist() == [crc32(b"".join(x[a:b].tobytes() for x in X[:last])) for a, b in zip(E, E[1:])]


def test_damage_is_found_and_stays_in_its_block():
    r = np.random.default_rng(3)
    T = r.integers(200, 700, 24).astype(np.int64)
    X = data(3, T, 9)
    E = np.r_[0, np.cumsum(T)]
    m = codec.train(X, E, sample_rows=4000)
    blobs = [bytearray(m.encode([x[a:b] for x in X])) for a, b in zip(E, E[1:])]
    size = np.array([len(b) for b in blobs])
    at = np.r_[0, np.cumsum(size)][:-1]
    good = b"".join(blobs)
    from zlib import crc32

    want = np.array([crc32(b"".join(x[a:b].tobytes() for x in X)) for a, b in zip(E, E[1:])], np.uint32)
    for force in (0, 1, 2):
        for _ in range(60):
            hurt = bytearray(good)
            i = int(r.integers(24))
            n = int(r.integers(1, 30))
            for q in r.integers(at[i], at[i] + size[i], n):
                hurt[q] = int(r.integers(256))
            if hurt == good:
                continue
            out = [np.zeros(E[-1], x.dtype) for x in X]
            ok, crc = m.decode_many(bytes(hurt), at, size, T, E[:-1], out, force=force)
            fine = ok & (crc == want)
            assert not fine[i] and fine.sum() == 23
    short = size.copy()
    short[5] = 3
    assert not m.decode_many(good, at, short, T, E[:-1], [np.zeros(E[-1], x.dtype) for x in X])[0][5]


def test_reader_load(tmp_path):
    r = np.random.default_rng(1)
    T = r.integers(1, 400, 30)
    ids = np.repeat(np.arange(30) * 2 + 1, T)
    n = len(ids)
    cols = {
        "state": np.cumsum(r.normal(size=(n, 6)), 0).astype(np.float32),
        "t": np.arange(n) / 30.0,
        "done": r.random(n) < 0.1,
        "small": r.integers(-9, 9, (n, 2)).astype(np.int8),
        "u16": r.integers(0, 60000, n).astype(np.uint16),
        "i32": r.integers(-(2**31), 2**31, n).astype(np.int32),
        "u64": r.integers(0, 2**64, n, dtype=np.uint64),
        "one": r.normal(size=(n, 1)),
    }
    f = tmp_path / "x.mrob"
    write(f, cols, ids, max_block_rows=150)
    with Reader(f) as q:
        for got, pick in (
            (q.load(), slice(None)),
            (q.load(episodes=[7, 3]), np.r_[np.flatnonzero(ids == 7), np.flatnonzero(ids == 3)]),
        ):
            assert list(got) == list(cols)
            for c in cols:
                assert got[c].dtype == cols[c].dtype and got[c].tobytes() == cols[c][pick].tobytes(), c
        part = q.load(["done", "state"])
        assert list(part) == ["done", "state"] and part["state"].tobytes() == cols["state"].tobytes()
        assert q.load([]) == {} and q.load(episodes=[])["state"].shape == (0, 6)
        room = {"small": np.zeros((n, 4), np.int8)[:, ::2]}
        q.load(["small"], out=room)
        assert (room["small"] == cols["small"]).all()
        with pytest.raises(ValueError):
            q.load(["t"], out={"t": np.zeros(n, np.float32)})
        with pytest.raises(KeyError):
            q.load(["no"])
        q.verify()
        at = q._boff[4]
    b = bytearray(f.read_bytes())
    b[at + 9] ^= 64
    f.write_bytes(b)
    with Reader(f) as q, pytest.raises(ValueError, match="damaged block 4"):
        q.load()
