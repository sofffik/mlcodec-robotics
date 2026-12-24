"""Every fault that the independent review of 2026-12-22 found stays fixed."""

import builtins
import json
import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
from mlcodec_robotics import dataset, quality


def _set(root, text=True, n=10, rows=40):
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "meta").mkdir()
    r = np.random.default_rng(0)
    N = n * rows
    x = np.cumsum(r.normal(size=(N, 3)), 0).astype("f4")
    t = {
        "episode_index": np.repeat(np.arange(n), rows),
        "frame_index": np.tile(np.arange(rows), n),
        "index": np.arange(N),
        "action": pa.FixedSizeListArray.from_arrays(x.ravel(), 3),
        "observation.state": pa.FixedSizeListArray.from_arrays((x + 0.1).ravel(), 3),
    }
    if text:
        t["words"] = [f"instruction {i * 7919}" for i in range(N)]
    pq.write_table(pa.table(t), root / "data/chunk-000/file-000.parquet")
    (root / "meta/info.json").write_bytes(b"\xef\xbb\xbf" + json.dumps({"fps": 10}).encode())
    return root


def test_damage_in_the_text_columns_is_noticed(tmp_path):
    dataset.pack(_set(tmp_path / "a"), tmp_path / "p")
    dataset.unpack(tmp_path / "p", tmp_path / "ok")
    f = tmp_path / "p/mrob/other.parquet"
    good = f.read_bytes()
    for at in np.linspace(5, len(good) - 5, 25).astype(int):
        b = bytearray(good)
        b[at] ^= 4
        f.write_bytes(bytes(b))
        with pytest.raises(ValueError, match="damaged"):
            dataset.unpack(tmp_path / "p", tmp_path / "bad")
        assert not (tmp_path / "bad").exists()
    assert [p.name for p in tmp_path.iterdir() if ".part" in p.name] == []


def test_bom_and_hidden_folders(tmp_path):
    root = _set(tmp_path / "a")
    (root / ".cache").mkdir()
    (root / ".cache/x").write_text("x")
    m = dataset.pack(root, tmp_path / "p")
    assert m["left_out"] == [".cache"]
    dataset.unpack(tmp_path / "p", tmp_path / "b")
    assert (tmp_path / "b/meta/info.json").read_bytes() == (root / "meta/info.json").read_bytes()


def test_a_failed_pack_leaves_nothing(tmp_path, monkeypatch):
    root = _set(tmp_path / "a")

    def broken(*a):
        raise RuntimeError("stop")

    monkeypatch.setattr(dataset, "_for_lerobot", broken)
    with pytest.raises(RuntimeError):
        dataset.pack(root, tmp_path / "p")
    assert [p.name for p in tmp_path.iterdir()] == ["a"]


def test_no_package_dcx_is_needed(tmp_path, monkeypatch):
    """the coders are built in; the package `dcx` on PyPI is somebody else's and must never be loaded"""
    av = pytest.importorskip("av")
    root = _set(tmp_path / "a")
    (root / "videos").mkdir()
    y, x = np.mgrid[:64, :64]
    with av.open(str(root / "videos/x.mkv"), "w") as c:
        s = c.add_stream("ffv1", rate=10)
        s.width = s.height = 64
        s.pix_fmt = "gray16le"
        for i in range(12):
            for k in s.encode(av.VideoFrame.from_ndarray((1000 + 40 * x + 3 * y + i).astype("u2"), format="gray16le")):
                c.mux(k)
        for k in s.encode():
            c.mux(k)
    real = builtins.__import__

    def no_dcx(name, *a, **k):
        if name.split(".")[0] == "dcx":
            raise AssertionError("the package dcx was asked for")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_dcx)
    m = dataset.pack(root, tmp_path / "p")
    d = next(d for d in m["files"] if d["path"].endswith(".mkv"))
    assert d["how"] == "video", d["why"]


def _episodes(n=30, rows=150):
    r = np.random.default_rng(1)
    E = []
    for _ in range(n):
        s = np.cumsum(np.cumsum(r.normal(size=(rows, 3)), 0) * 0.02, 0)
        s = np.round(s, 2)
        E.append(np.c_[s, np.r_[s[2:], s[-1:], s[-1:]]].astype("f4"))
    E[7][:] = E[7][0]
    E[15][:, 1] += r.normal(size=rows).astype("f4") * 3
    return E


NAMES, GROUPS = [f"s{i}" for i in range(3)] + [f"a{i}" for i in range(3)], np.repeat([0, 1], 3)


@pytest.mark.parametrize("extra", ["nothing", "nan", "inf", "one row", "a whole channel"])
def test_one_bad_value_hides_nothing(extra):
    E = _episodes()
    if extra == "nan":
        E[20][50, 2] = np.nan
    if extra == "inf":
        E[20][50, 2] = np.inf
    if extra == "a whole channel":
        E[20][:, 2] = np.nan
    if extra == "one row":
        E[20] = E[20][:1]
    F = quality.examine(E, NAMES, GROUPS, list(range(30)))
    got = {(f.episode, f.kind) for f in F}
    assert (7, "idle") in got and 15 in {e for e, _ in got}
    if extra != "nothing":
        assert (20, "short" if extra == "one row" else "missing") in got


def test_only_tiny_episodes_is_an_error():
    with pytest.raises(ValueError, match="at least 8"):
        quality.examine([np.zeros((1, 2), "f4")] * 9, ["a", "b"], np.array([0, 1]), list(range(9)))


def test_turn_needs_an_angle_that_goes_on():
    E = _episodes()
    names = NAMES + ["yaw", "switch", "round"]
    G = np.r_[GROUPS, 0, 0, 0]
    t = np.arange(150)
    r = np.random.default_rng(3)

    def more(e, k):
        yaw = (r.uniform(0, 6) + 0.06 * t + np.pi) % (2 * np.pi) - np.pi
        sw = np.where((t // 9 + k) % 2, 3.0, -3.0)
        rd = (r.uniform(0, 6) + 0.05 * t) % (2 * np.pi)
        return np.c_[e, yaw, sw, rd].astype("f4")

    F = quality.examine([more(e, k) for k, e in enumerate(E)], names, G, list(range(30)))
    got = {f.column for f in F if f.kind == "turn"}
    assert "yaw" in got and "round" in got and "switch" not in got


def test_sensors_come_first_whatever_the_file_says(tmp_path):
    _, names, groups, _ = quality.load(_set(tmp_path / "a"))
    assert names[0].startswith("observation.state") and names[-1].startswith("action")
