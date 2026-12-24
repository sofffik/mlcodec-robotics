"""Camera frames that a LeRobot dataset keeps as pictures (PNG or TIFF inside the parquet files): stored without any loss, read from
any row. Copyright (c) 2026 Sofia Budman.

    compress_frames("dataset", "data.mrof")
    with FrameReader("data.mrof") as f: x = f.frames("observation.images.top", episode=3, start=100, length=2)      # uint8, n x h x w x 3

Every picture is coded alone, so that any row is read at once: 8-bit pictures as lossless WebP (by Pillow; not a codec of ours), 16-bit grey, which is
depth, with the 16-bit coder DCX16 (built in, from https://github.com/sofffik/ffmpeg-dcx). With `gop` 8-bit pictures are coded as a video with DCXV instead:
a keyframe every `gop` frames, for storage, many times slower to read in random order. An episode of a camera that would not get smaller stays as it is. So the file never holds more picture bytes than the dataset did,
and pictures that are JPEG already stay JPEG. Videos (mp4) are lossy already; recoding them without loss makes them larger,
so they are not touched. Only plain PNG (8-bit grey or RGB, 16-bit grey, no other chunks than the pixels) is ever replaced: its PIXELS come back bit for
bit, in a PNG with other bytes. Everything else (JPEG, TIFF, 16-bit colour, text, colour profiles, ...) is kept byte for byte.

File: "MROFRM02", pictures and packets, index (zlib JSON, with a CRC-32 of every packet), its length and CRC-32, "MROFRM02".
"""

import io
import json
import os
import struct
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .lerobot import _natural, _pyarrow

MAGIC = b"MROFRM02"
_H = np.uint8(128)


def _dcx():
    """the built-in coders for video and 16-bit depth; loaded on first use"""
    from . import _dcx as dcx

    return dcx


def _plain_png(b, bits=8):
    """True for an 8-bit grey or RGB PNG (or a 16-bit grey one) that holds nothing but pixels: the file itself is read, since Pillow opens 16-bit colour as 8-bit"""
    if len(b) < 57 or b[:8] != b"\x89PNG\r\n\x1a\n":
        return False
    at = 8
    names = []
    while at + 12 <= len(b):
        (n,) = struct.unpack_from(">I", b, at)
        names.append(b[at + 4 : at + 8])
        at += 12 + n
    return (
        at == len(b)
        and names[0] == b"IHDR"
        and names[-1] == b"IEND"
        and set(names[1:-1]) == {b"IDAT"}
        and b[24] == bits
        and b[25] in ((0, 2) if bits == 8 else (0,))
    )


def _array(b):
    """the pixels of a picture that is kept as it is, as Pillow gives them; ValueError where Pillow would drop the low bits"""
    from PIL import Image

    im = Image.open(io.BytesIO(b))
    deep = (
        b[24] == 16 and b[25] != 0
        if im.format == "PNG"
        else im.format == "TIFF" and max(im.tag_v2.get(258, (1,))) > 8 and len(im.getbands()) > 1
    )
    if deep:
        raise ValueError(
            "a picture with 16 bits per colour: Pillow would cut them to 8; take the stored bytes from pictures()"
        )
    return np.asarray(im)


def _pictures(blobs):
    """the pictures as one array n x h x w [x 3], or None when they cannot be replaced by their pixels alone"""
    from PIL import Image

    if any(b is None or not (_plain_png(b) or _plain_png(b, 16)) for b in blobs):
        return None
    try:
        out = [np.asarray(Image.open(io.BytesIO(b))) for b in blobs]
    except (OSError, SyntaxError, ValueError, zlib.error):
        return None  # a broken picture stays as it is
    return (
        np.stack(out)
        if len({a.shape for a in out}) == 1
        and len({a.dtype for a in out}) == 1
        and out[0].dtype in (np.uint8, np.uint16)
        else None
    )


def _planes(a):
    return (a,) if a.ndim == 2 else (a[..., 1], a[..., 2] - a[..., 1] + _H, a[..., 0] - a[..., 1] + _H)


def _pixels(p):
    if len(p) == 1:
        return p[0]
    a = np.empty(p[0].shape + (3,), np.uint8)
    a[..., 1] = p[0]
    a[..., 2] = p[1] + p[0] + _H
    a[..., 0] = p[2] + p[0] + _H
    return a


def _encode(x, gop, version):
    dcx = _dcx()
    h, w = x.shape[1:3]
    e = dcx.VideoEncoder(
        w, h, "gray" if x.ndim == 3 else "yuv444p", gop=gop, slices=1 if h < 200 else 4, version=version
    )
    out = []
    for i, f in enumerate(x):
        p, key = e.encode(*_planes(f))
        out.append(p)
        if i % gop == 0 and not key:
            raise RuntimeError("the encoder gave no keyframe")
    return out


def _decode(packets, kind, h, w, threads=1, grey=False):
    if kind == "webp":
        return [np.asarray(_picture(p, kind, grey)) for p in packets]
    dcx = _dcx()
    if kind == "depth16":
        return [dcx.decode_depth16(p, w, h, threads=threads) for p in packets]
    d = dcx.VideoDecoder(w, h, threads=threads)
    return [_pixels(d.decode(p)) for p in packets]


def _webp(x):
    from PIL import Image

    b = io.BytesIO()
    Image.fromarray(x).save(b, "WEBP", lossless=True, method=4, quality=50)
    return b.getvalue()


def _picture(b, kind="bytes", grey=False):
    """a stored picture that is coded alone, as Pillow opens it"""
    from PIL import Image

    im = Image.open(io.BytesIO(b))
    return im.convert("L") if kind == "webp" and grey else im  # WebP has no grey: three equal channels


def _store(blobs, gop):
    """(kind, height, width, packets) of one camera in one episode"""
    plain = [b or b"" for b in blobs]
    best = ("bytes", 0, 0, plain)
    x = _pictures(blobs)
    if x is None:
        return best
    h, w = x.shape[1:3]
    size = sum(map(len, plain))
    if x.dtype == np.uint16:
        tries = [("depth16", [_dcx().encode_depth16(f) for f in x])]  # each frame alone
    elif gop:
        tries = [("dcxv", _encode(x, gop, 3))]
        old = _encode(x, gop, 2)  # version 2 decodes about 5 times slower
        if sum(map(len, old)) < 0.9 * sum(map(len, tries[0][1])):
            tries = [("dcxv", old)]
    elif max(h, w) > 16383:
        return best  # the limit of WebP
    else:
        with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            tries = [("webp", list(pool.map(_webp, x)))]
    for kind, p in tries:
        if sum(map(len, p)) < size:
            if np.stack(_decode(p, kind, h, w, grey=x.ndim == 3)).tobytes() != x.tobytes():
                raise RuntimeError("a decoded frame differs from its source")
            best = (kind, h, w, p)
            size = sum(map(len, p))
    return best


def _camera_columns(pa, schema):
    return [f.name for f in schema if pa.types.is_struct(f.type) and {"bytes", "path"} == {g.name for g in f.type}]


def _episodes(dataset_dir, rows=64):
    """(column, episode, pictures, paths) for every camera and every run of rows of one episode"""
    pa = _pyarrow()
    root = Path(dataset_dir)
    held = {}
    now = None
    for p in sorted((root / "data").rglob("*.parquet"), key=lambda q: _natural(q.relative_to(root).as_posix())):
        f = pa.parquet.ParquetFile(p)
        cams = _camera_columns(pa, f.schema_arrow)
        for t in f.iter_batches(rows, columns=["episode_index", *cams]):
            ids = t.column("episode_index").to_numpy(zero_copy_only=False)
            cut = [0, *(np.flatnonzero(np.diff(ids)) + 1).tolist(), len(ids)]
            for a, b in zip(cut[:-1], cut[1:]):
                if a == b:
                    continue
                if now is not None and ids[a] != now:
                    for c, (x, y) in held.items():
                        yield c, now, x, y
                    held = {}
                now = int(ids[a])
                for c in cams:
                    x, y = held.setdefault(c, ([], []))
                    s = t.column(c).slice(a, b - a)
                    if s.null_count:
                        raise ValueError(f"{c}, episode {now}: null pictures are not supported")
                    x += s.field("bytes").to_pylist()
                    y += s.field("path").to_pylist()
    for c, (x, y) in held.items():
        yield c, now, x, y


def compress_frames(dataset_dir: str | os.PathLike, out_file: str | os.PathLike, gop: int | None = None) -> dict:
    """Store every picture column of `dataset_dir/data`. Returns {"shipped": bytes before, "stored": bytes after}.

    gop: None = every picture alone, for training. A number = a video with a keyframe every so many frames, for storage: a read decodes up to
    `gop` - 1 frames it does not need."""
    if gop is not None and gop < 1:
        raise ValueError("gop must be at least 1")
    index: dict[str, list] = {}
    before = 0
    tmp = f"{out_file}.part"
    try:
        with open(tmp, "wb") as f:
            f.write(MAGIC)
            seen = set()
            for c, e, blobs, paths in _episodes(dataset_dir):
                if (c, e) in seen:
                    raise ValueError(f"the rows of episode {e} are not contiguous")
                seen.add((c, e))
                kind, h, w, p = _store(blobs, gop)
                before += sum(len(b or b"") for b in blobs)
                index.setdefault(c, []).append(
                    dict(
                        episode=e,
                        kind=kind,
                        h=h,
                        w=w,
                        grey=kind == "webp" and _picture(blobs[0]).mode == "L",
                        at=f.tell(),
                        sizes=[-1 if b is None else len(q) for q, b in zip(p, blobs)],
                        crc=[zlib.crc32(q) for q in p],
                        paths=None if all(y is None for y in paths) else paths,
                    )
                )
                for q in p:
                    f.write(q)
            if not index:
                raise ValueError("the dataset has no picture columns (frames in mp4 files stay as they are)")
            stored = f.tell() - len(MAGIC)
            z = zlib.compress(json.dumps(dict(gop=gop or 1, columns=index)).encode(), 9)
            f.write(z + struct.pack("<QI", len(z), zlib.crc32(z)) + MAGIC)
        os.replace(tmp, out_file)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return dict(shipped=before, stored=stored)


class FrameReader:
    """threads: decoding threads for one frame. May be shared between threads and sent to worker processes."""

    def __init__(self, path, threads=1):
        self.path = os.fspath(path)
        self.threads = threads
        self._open()
        f = self._file
        f.seek(0, 2)
        size = f.tell()
        tail = len(MAGIC) + 12
        if size < tail + len(MAGIC):
            raise ValueError("not a frame file")
        f.seek(size - tail)
        n, crc = struct.unpack("<QI", f.read(12))
        good = f.read() == MAGIC
        f.seek(0)
        if not good or f.read(len(MAGIC)) != MAGIC or n > size - tail - len(MAGIC):
            raise ValueError("not a frame file, or cut short")
        f.seek(size - tail - n)
        z = f.read(n)
        if zlib.crc32(z) != crc:
            raise ValueError("damaged frame file")
        d = json.loads(zlib.decompress(z))
        self.gop = d["gop"]
        self._at = {}
        for c, eps in d["columns"].items():
            for e in eps:
                e["off"] = np.r_[0, np.cumsum(np.maximum(e["sizes"], 0))] + e["at"]
            self._at[c] = {e["episode"]: e for e in eps}
        self.columns = list(self._at)

    def _open(self):
        self._file = open(self.path, "rb")
        self._lock = threading.Lock()
        self._pid = os.getpid()

    def __getstate__(self):
        d = dict(self.__dict__)
        del d["_file"], d["_lock"]
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        self._open()

    def close(self):
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def _packets(self, e, a, b):
        if self._pid != os.getpid():
            self._open()  # after a fork the file position would be shared
        with self._lock:
            self._file.seek(int(e["off"][a]))
            z = self._file.read(int(e["off"][b] - e["off"][a]))
        o = e["off"][a : b + 1] - e["off"][a]
        z = [z[p:q] for p, q in zip(o[:-1].tolist(), o[1:].tolist())]
        if [zlib.crc32(q) for q in z] != e["crc"][a:b]:
            raise ValueError("damaged frame file")
        return z

    def episodes(self, column: str) -> list[int]:
        return list(self._at[column])

    def length(self, column: str, episode: int) -> int:
        return len(self._at[column][episode]["sizes"])

    def kind(self, column: str, episode: int) -> str:
        return self._at[column][episode]["kind"]

    def frames(self, column: str, episode: int, start: int = 0, length: int | None = None) -> np.ndarray:
        """rows start .. start + length - 1 of the episode as one array: uint8 n x h x w x 3, n x h x w for grey, uint16 for 16-bit depth;
        pictures kept as they are (palette, alpha, ...) come as Pillow gives them"""
        e = self._at[column][episode]
        n = len(e["sizes"])
        length = n - start if length is None else length
        if start < 0 or length < 1 or start + length > n:
            raise IndexError("rows outside the episode")
        if e["kind"] == "bytes":
            return np.stack([_array(b) for b in self._packets(e, start, start + length)])
        a = start - start % self.gop if e["kind"] == "dcxv" else start
        return np.stack(
            _decode(self._packets(e, a, start + length), e["kind"], e["h"], e["w"], self.threads, e.get("grey", False))[
                start - a :
            ]
        )

    def stored(self, column: str, episode: int, i: int):
        """the stored bytes of one picture"""
        return self._packets(self._at[column][episode], i, i + 1)[0]

    def picture(self, column: str, episode: int, i: int):
        """one picture as Pillow gives it, or None where pictures are not coded alone"""
        e = self._at[column][episode]
        return (
            _picture(self.stored(column, episode, i), e["kind"], e.get("grey", False))
            if e["kind"] in ("bytes", "webp")
            else None
        )

    def pictures(self, column: str, episode: int) -> tuple[list, list]:
        """(encoded pictures, their paths) of an episode, as a parquet file holds them; those that were coded are written anew as PNG"""
        e = self._at[column][episode]
        n = len(e["sizes"])
        paths = e["paths"] or [None] * n
        if e["kind"] == "bytes":
            return [None if s < 0 else b for b, s in zip(self._packets(e, 0, n), e["sizes"])], paths
        from PIL import Image

        out = []
        for a in self.frames(column, episode):
            b = io.BytesIO()
            Image.fromarray(a).save(b, "PNG")
            out.append(b.getvalue())
        return out, paths


def verify_frames(dataset_dir: str | os.PathLike, file: str | os.PathLike) -> int:
    """Compare every picture of the dataset with the file, pixel for pixel; ValueError on any difference. Returns the number of pictures."""
    n = 0
    seen = set()
    with FrameReader(file) as r:
        for c, e, blobs, paths in _episodes(dataset_dir):
            if c not in r._at or e not in r._at[c] or r.length(c, e) != len(blobs):
                raise ValueError(f"{c}, episode {e}: not the same pictures")
            seen.add((c, e))
            n += len(blobs)
            if (r._at[c][e]["paths"] or [None] * len(blobs)) != list(paths):
                raise ValueError(f"{c}, episode {e}: paths differ")
            if r.kind(c, e) == "bytes":
                same = r.pictures(c, e)[0] == blobs
            else:
                x = r.frames(c, e)
                y = _pictures(blobs)
                same = y is not None and x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
            if not same:
                raise ValueError(f"{c}, episode {e}: pictures differ")
        if seen != {(c, e) for c in r._at for e in r._at[c]}:
            raise ValueError("the file holds episodes that the dataset does not")
    return n
