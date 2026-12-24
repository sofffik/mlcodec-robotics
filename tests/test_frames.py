import io
import os
import pickle
import struct
import zlib
import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
Image = pytest.importorskip("PIL.Image")
import pyarrow.parquet as pq
from mlcodec_robotics import FrameReader, compress, compress_frames, restore, verify_frames

LEN = [23, 1, 12]


def picture(a, fmt="PNG"):
    b = io.BytesIO()
    Image.fromarray(a).save(b, fmt)
    return b.getvalue()


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    r = np.random.default_rng(0)
    d = tmp_path_factory.mktemp("set")
    (d / "data/chunk-000").mkdir(parents=True)
    ids = np.repeat(np.arange(3), LEN)
    T = len(ids)
    y, x = np.mgrid[:50, :64]
    P = {k: [] for k in ("rgb", "gray", "depth", "tiff", "jpg", "noise")}
    for t in range(T):
        f = np.stack([x * 3 + t, y * 4 - t, x + y], -1) % 256
        f[10:20, (t * 2) % 40 : (t * 2) % 40 + 9] = 250
        P["rgb"].append(f.astype("u1"))
        P["gray"].append(f[..., 0].astype("u1"))
        P["depth"].append((800 + 7 * x + 3 * y + t).astype("u2"))
        P["tiff"].append(P["depth"][-1] * 3)
        P["jpg"].append(f.astype("u1"))
        P["noise"].append(r.integers(0, 256, (20, 20, 3), dtype="u1"))
    st = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    cols = {
        "obs." + k: pa.array(
            [
                dict(
                    bytes=picture(a, {"jpg": "JPEG", "tiff": "TIFF"}.get(k, "PNG")),
                    path=f"{k}_{t}.png" if k == "rgb" else None,
                )
                for t, a in enumerate(v)
            ],
            type=st,
        )
        for k, v in P.items()
    }
    t = pa.table({**cols, "action": pa.array(np.cumsum(r.normal(size=T)).astype("f4")), "episode_index": pa.array(ids)})
    for i, (a, b) in enumerate([(0, 10), (10, 24), (24, T)]):
        pq.write_table(t.slice(a, b - a), d / f"data/chunk-000/file-{i:03d}.parquet", row_group_size=7)
    return d, P, ids


@pytest.mark.parametrize("gop", [None, 5])
def test_every_window(dataset, gop, tmp_path):
    d, P, ids = dataset
    f = tmp_path / "f.mrof"
    s = compress_frames(d, f, gop=gop)
    assert s["stored"] < s["shipped"]
    assert verify_frames(d, f) == 6 * len(ids)
    with FrameReader(f) as r:
        r = pickle.loads(pickle.dumps(r))
        assert (
            r.kind("obs.jpg", 0) == "bytes"
            and r.kind("obs.noise", 0) in ("bytes", "webp")
            and r.kind("obs.rgb", 0) == ("dcxv" if gop else "webp")
            and r.kind("obs.depth", 0) == "depth16"
            and r.kind("obs.tiff", 0) == "bytes"
        )
        for k, v in P.items():
            for e in range(3):
                want = np.stack([v[i] for i in np.flatnonzero(ids == e)])
                if k == "jpg":
                    want = np.stack([np.asarray(Image.open(io.BytesIO(picture(a, "JPEG")))) for a in want])
                for a in range(LEN[e]):
                    for n in {1, 2, LEN[e] - a}:
                        if a + n <= LEN[e]:
                            x = r.frames("obs." + k, e, a, n)
                            assert x.dtype == want.dtype and x.tobytes() == want[a : a + n].tobytes()
        for a, n in ((-1, 1), (0, 24), (22, 2), (3, 0)):
            with pytest.raises(IndexError):
                r.frames("obs.rgb", 0, a, n)


def test_whole_dataset_comes_back(dataset, tmp_path):
    d, P, ids = dataset
    with pytest.warns(UserWarning):
        compress(d, tmp_path / "n.mrob", skip_other=True)
    compress_frames(d, tmp_path / "f.mrof")
    restore(tmp_path / "n.mrob", tmp_path / "out", frames=tmp_path / "f.mrof")
    for p in (d / "data").rglob("*.parquet"):
        a, b = pq.read_table(p), pq.read_table(tmp_path / "out" / p.relative_to(d))
        assert a.schema.equals(b.schema, check_metadata=True) and a.num_rows == b.num_rows
        for x, y in zip(a["obs.rgb"].to_pylist(), b["obs.rgb"].to_pylist()):
            assert x["path"] == y["path"] and np.array_equal(
                np.asarray(Image.open(io.BytesIO(x["bytes"]))), np.asarray(Image.open(io.BytesIO(y["bytes"])))
            )
        assert all(Image.open(io.BytesIO(y["bytes"])).format == "TIFF" for y in b["obs.tiff"].to_pylist())
        assert a["obs.jpg"].equals(b["obs.jpg"]) and a["action"].equals(b["action"])
    verify_frames(tmp_path / "out", tmp_path / "f.mrof")


def test_damage(dataset, tmp_path):
    d, _, _ = dataset
    f = tmp_path / "f.mrof"
    compress_frames(d, f)
    b = f.read_bytes()
    for bad in (b[:-1], b[:40], b[:-30] + b"x" + b[-29:]):
        f.write_bytes(bad)
        with pytest.raises(ValueError):
            FrameReader(f)
    r = np.random.default_rng(1)
    f.write_bytes(b)
    with FrameReader(f) as g:
        at = g._at["obs.rgb"][0]
        lo, hi = int(at["off"][0]), int(at["off"][-1])
    for q in r.integers(lo, hi, 20):
        f.write_bytes(b[:q] + bytes([b[q] ^ 4]) + b[q + 1 :])
        with FrameReader(f) as g, pytest.raises(ValueError):
            g.frames("obs.rgb", 0)


def one(tmp_path, blobs, paths=None):
    """a dataset of one episode, its frame file, and what the file gives back"""
    d = tmp_path / "one"
    (d / "data").mkdir(parents=True, exist_ok=True)
    st = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    pq.write_table(
        pa.table(
            {
                "cam": pa.array(
                    [None if b is None else dict(bytes=b, path=p) for b, p in zip(blobs, paths or [None] * len(blobs))],
                    type=st,
                ),
                "episode_index": pa.array([0] * len(blobs)),
            }
        ),
        d / "data/file-000.parquet",
    )
    f = tmp_path / "one.mrof"
    compress_frames(d, f)
    verify_frames(d, f)
    r = FrameReader(f)
    return r, r.kind("cam", 0), *r.pictures("cam", 0)


def png(depth, colour, rows, *extra, after=()):
    c = lambda k, x: struct.pack(">I", len(x)) + k + x + struct.pack(">I", zlib.crc32(k + x))
    h, w = len(rows), 40
    return (
        b"\x89PNG\r\n\x1a\n"
        + c(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, colour, 0, 0, 0))
        + b"".join(c(*e) for e in extra)
        + c(b"IDAT", zlib.compress(b"".join(b"\0" + r for r in rows), 0))
        + b"".join(c(*e) for e in after)
        + c(b"IEND", b"")
    )


def test_only_plain_png_is_replaced(tmp_path):
    rows = [bytes(120)] * 30
    good = png(8, 2, rows)
    r, kind, out, _ = one(tmp_path, [good] * 5)
    assert kind == "webp" and np.array_equal(r.frames("cam", 0), np.zeros((5, 30, 40, 3), "u1"))
    r.close()
    big = io.BytesIO()
    Image.fromarray(np.zeros((30, 40, 3), "u1")).save(big, "TIFF")
    deep = png(16, 2, [bytes(240)] * 30)
    for b in (
        deep,
        png(8, 2, rows, (b"tEXt", b"a\0b")),
        png(8, 2, rows, after=((b"tEXt", b"a\0b"),)),
        png(8, 2, rows, (b"prVt", b"x")),
        png(4, 0, [bytes(20)] * 30),
        good + b"tail",
        good[:-20],
        b"",
        b"nonsense",
        big.getvalue(),
    ):
        r, kind, out, _ = one(tmp_path, [good, b, good])
        assert kind == "bytes" and out == [good, b, good]
        if b is deep:
            with pytest.raises(ValueError):
                r.frames("cam", 0)
        r.close()
    r, _, _, paths = one(tmp_path, [good] * 2, ["", ""])
    assert paths == ["", ""]
    r.close()
    with pytest.raises(ValueError):
        one(tmp_path, [good, None])


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_reader_after_fork(dataset, tmp_path):
    import multiprocessing as mp

    d, P, ids = dataset
    f = tmp_path / "f.mrof"
    compress_frames(d, f)
    with FrameReader(f) as r:

        def work(q):
            q.put(all(r.frames("obs.rgb", 0, i % 23, 1)[0].tobytes() == P["rgb"][i % 23].tobytes() for i in range(400)))

        c = mp.get_context("fork")
        q = c.Queue()
        p = [c.Process(target=work, args=(q,)) for _ in range(4)]
        [x.start() for x in p]
        assert all(q.get(timeout=60) for _ in p)
        [x.join() for x in p]


def test_batches(dataset, tmp_path):
    pytest.importorskip("torch")
    from mlcodec_robotics import EpisodeWindows

    d, P, ids = dataset
    with pytest.warns(UserWarning):
        compress(d, tmp_path / "n.mrob", skip_other=True)
    compress_frames(d, tmp_path / "f.mrof", gop=4)
    s = EpisodeWindows(
        tmp_path / "n.mrob", 4, frames=tmp_path / "f.mrof", cameras=["obs.rgb", "obs.depth"], frame_offsets=(-1, 0, 30)
    )
    idx = [0, 22, 23, 24, 35, 7]
    B = s[idx]
    for q, i in enumerate(idx):
        e = np.flatnonzero(ids == ids[i])
        rows = np.clip([i - 1, i, i + 30], e[0], e[-1])
        for c, k in (("obs.rgb", "rgb"), ("obs.depth", "depth")):
            want = np.stack([P[k][j] for j in rows])
            want = want.astype("i4") if k == "depth" else want
            assert B[c][q].numpy().tobytes() == want.tobytes() == s[i][c].numpy().tobytes()
