import json
from fractions import Fraction
import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
av = pytest.importorskip("av")
import pyarrow.parquet as pq
from mlcodec_robotics import VideoReader, pack, recode, restore_video, unpack
from mlcodec_robotics.__main__ import main
from mlcodec_robotics import video
import test_lerobot


def shots(pix, n=12, h=96, w=128):
    y, x = np.mgrid[:h, :w]
    r = np.random.default_rng(3)
    top = {"gray16le": 65535, "gray12le": 4095}.get(pix, 255)
    out = []
    for t in range(n):
        if pix.startswith("gray1"):
            a = 900 + 5 * x + 2 * y + 3 * t + r.integers(0, 3, (h, w))
            a[20:40, 30:50] = 0
            out.append([(a % (top + 1)).astype("<u2")])
        else:
            q = ((x * 2 + t) % 200 + r.integers(0, 4, (h, w))).astype("u1")
            c = (h // 2, w // 2) if pix == "yuv420p" else (h, w)
            g = [q, (y + t).astype("u1"), (x + 9).astype("u1")]
            out.append(
                [q]
                if pix == "gray"
                else [np.stack([*g, 0 * q], -1)]
                if pix == "bgr0"
                else [q, (y[: c[0], : c[1]] + t).astype("u1"), (x[: c[0], : c[1]] + 9).astype("u1")]
            )
    if n > 5:
        out[5] = out[4]
    return out


def write(path, codec, pix, frames, options=None, rate=30):
    h, w = frames[0][0].shape[:2]
    with av.open(str(path), "w") as f:
        s = f.add_stream(codec, rate=rate, options=options or {})
        c = s.codec_context
        c.width, c.height, c.pix_fmt = w, h, pix
        for t, planes in enumerate(frames):
            x = av.VideoFrame(w, h, pix)
            x.pts = t + (t > 7)  # a gap in the times
            x.time_base = Fraction(1, rate)
            for p, a in zip(x.planes, planes):
                b = np.zeros((p.height, p.line_size), "u1")
                a = np.ascontiguousarray(a).view("u1").reshape(p.height, -1)
                b[:, : a.shape[1]] = a
                p.update(b)
            for q in s.encode(x):
                f.mux(q)
        for q in s.encode(None):
            f.mux(q)


X265 = {"x265-params": "lossless=1:log-level=error"}
EXACT = [
    ("ffv1", "gray16le", "mkv", {}),
    ("libx265", "gray12le", "mp4", X265),
    ("ffv1", "yuv420p", "mkv", {}),
    ("ffv1", "gray", "mkv", {}),
    ("libx264", "yuv420p", "mp4", {"qp": "0"}),
    ("utvideo", "gbrp", "avi", {}),
    ("ffv1", "bgr0", "mkv", {}),
]


@pytest.mark.parametrize("codec,pix,end,options", EXACT)
def test_exact_video(tmp_path, codec, pix, end, options):
    x = shots(pix)
    src, dst, back = tmp_path / f"a.{end}", tmp_path / "a.mrov", tmp_path / f"b.{end}"
    write(src, codec, pix, x, options)
    why = recode(src, dst)
    print(codec, pix, why)
    assert why is None
    assert dst.stat().st_size < src.stat().st_size
    with VideoReader(dst) as v:
        assert len(v) == 12
        for a, n in ((0, 12), (3, 4), (5, 1), (11, 1)):
            for got, want in zip(v.frames(a, n), zip(*x[a : a + n]), strict=True):
                assert np.array_equal(got, np.stack(want))
        with pytest.raises(IndexError):
            v.frames(10, 3)
    restore_video(dst, back)
    assert video._same(src, back)
    b = bytearray(dst.read_bytes())
    b[60] ^= 1
    dst.write_bytes(b)
    with pytest.raises(ValueError), VideoReader(dst) as v:
        v.frames()


def test_whole_dataset(tmp_path):
    root = tmp_path / "set"
    test_lerobot.dataset(root, "v3", extra=True)
    (root / "meta").mkdir(exist_ok=True)
    (root / "meta/info.json").write_text('{"fps": 30}')
    (root / "README.md").write_text("hello")
    v = root / "videos/observation.images.top/chunk-000"
    v.mkdir(parents=True)
    write(v / "file-000.mp4", "libx264", "yuv420p", shots("yuv420p"), {"crf": "30"})
    (v / "file-001.mp4").write_bytes(b"not a video")
    write(v / "file-002.mkv", "ffv1", "gray16le", shots("gray16le"))
    m = pack(root, tmp_path / "p")
    how = {d["path"].split("/")[-1]: (d["how"], d["why"]) for d in m["files"]}
    print(how)
    assert (
        how["file-000.mp4"][0] == how["file-001.mp4"][0] == "copy"
        and how["info.json"][0] == "changed"
        and "times more" in how["file-000.mp4"][1]
        and "cannot be read" in how["file-001.mp4"][1]
    )
    assert how["file-002.mkv"][0] == "video"
    assert (
        m["tables"] == {"numbers": "numbers.mrob", "other": "other.parquet"}
        and (tmp_path / "p/mrob/manifest.json").exists()
        and m["packed"]
        == sum(p.stat().st_size for p in (tmp_path / "p").rglob("*") if p.is_file() and p.name != "manifest.json")
    )
    assert all(any(q.iterdir()) for q in (tmp_path / "p/mrob/videos").rglob("*") if q.is_dir())
    unpack(tmp_path / "p", tmp_path / "q")
    a, b = ({p.relative_to(r).as_posix() for p in r.rglob("*") if p.is_file()} for r in (root, tmp_path / "q"))
    assert a == b
    for rel in a:
        x, y = root / rel, tmp_path / "q" / rel
        if rel.endswith(".parquet"):
            s, t = pq.read_table(x), pq.read_table(y)
            assert s.schema.equals(t.schema, check_metadata=True)
            assert [
                c.to_numpy(zero_copy_only=False).tobytes()
                if pa.types.is_primitive(c.type) and not pa.types.is_boolean(c.type)
                else c.to_pylist()
                for n, c in zip(s.column_names, s.columns)
                if n != "observation.state"
            ] == [
                c.to_numpy(zero_copy_only=False).tobytes()
                if pa.types.is_primitive(c.type) and not pa.types.is_boolean(c.type)
                else c.to_pylist()
                for n, c in zip(t.column_names, t.columns)
                if n != "observation.state"
            ]
        elif rel.endswith(".mkv"):
            assert video._same(x, y)
        else:
            assert x.read_bytes() == y.read_bytes()
    with pytest.raises(FileExistsError):
        pack(root, tmp_path / "p")
    with pytest.raises(ValueError):
        pack(root, root / "inside")
    n = json.loads((tmp_path / "p/mrob/manifest.json").read_text())
    next(d for d in n["files"] if d["how"] == "copy")["path"] = "../evil"
    (tmp_path / "p/mrob/manifest.json").write_text(json.dumps(n))
    with pytest.raises(ValueError):
        unpack(tmp_path / "p", tmp_path / "z")


def test_command_line(tmp_path, capsys):
    root = tmp_path / "set"
    test_lerobot.dataset(root, "v2")
    assert main(["pack", str(root), str(tmp_path / "p")]) == 0
    assert "in all" in capsys.readouterr().out
    assert main(["unpack", str(tmp_path / "p"), str(tmp_path / "q")]) == 0
