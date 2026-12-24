"""Video files coded again without any loss, only where that saves space. Copyright (c) 2026 Sofia Budman.

Most robot videos (h264, AV1) lost their detail already; storing their pixels exactly takes many times more than the file, so they
stay as they are. Files that hold their pixels exactly (depth in FFV1 or lossless HEVC, camera video without loss) often do get
smaller. No list of codecs decides this: `recode` codes a few frames and compares them with what the file spends on a frame.

    recode("depth.mkv", "depth.mrov")        # None, or why the video is better left alone
    with VideoReader("depth.mrov") as v: planes = v.frames(100, 4)
    restore_video("depth.mrov", "depth.mkv")

What comes back: every pixel, every timestamp, the size, pixel format, colour description and codec. The bytes of the file differ, and
free-text tags of the container are not kept. `recode` proves this on the whole file before it answers None.
File: "MROVID01", packets, index (zlib JSON with a CRC-32 of every packet), its length and CRC-32, "MROVID01".
"""

import json
import os
import struct
import threading
import zlib
from fractions import Fraction

import numpy as np

from .frames import _H, _dcx

MAGIC = b"MROVID01"
# pixel format -> (coder, its format, type of a value)
FORMATS = {
    "gray16le": ("depth16", None, "<u2"),
    "gray12le": ("depth16", None, "<u2"),
    "gray10le": ("depth16", None, "<u2"),
    "gray": ("dcxv", "gray", "u1"),
    "yuv420p": ("dcxv", "yuv420p", "u1"),
    "yuv422p": ("dcxv", "yuv422p", "u1"),
    "yuv444p": ("dcxv", "yuv444p", "u1"),
    "gbrp": ("dcxv", "yuv444p", "u1"),
    "bgr0": ("dcxv", "yuv444p", "u1"),
    "yuv420p10le": ("dcxv", "yuv420p10", "<u2"),
    "yuv422p10le": ("dcxv", "yuv422p10", "<u2"),
    "yuv444p10le": ("dcxv", "yuv444p10", "<u2"),
}
# how to write the same codec again without loss
_LOSSLESS = {
    "ffv1": {"level": "3", "slicecrc": "1"},
    "h264": {"qp": "0", "preset": "fast"},
    "hevc": {"x265-params": "lossless=1:log-level=error", "preset": "fast"},
    "huffyuv": {},
    "ffvhuff": {},
    "utvideo": {},
    "rawvideo": {},
}
_ENCODER = {"h264": "libx264", "hevc": "libx265"}
_COLOUR = ("color_range", "colorspace", "color_primaries", "color_trc")


class _Leave(Exception):
    """the video is better left as it is; says why"""


def _av():
    try:
        import av
    except ImportError as e:
        raise ImportError("video files need PyAV: pip install av") from e
    return av


def _planes(frame, dtype):
    out = []
    for p in frame.planes:
        a = np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[: p.height]
        packed = frame.format.name == "bgr0"
        a = a[:, : p.width * (4 if packed else np.dtype(dtype).itemsize)].copy().view(dtype)
        out.append(a.reshape(p.height, p.width, 4) if packed else a)
    return out


def _to_coder(pix, p):
    """colour as G, B - G, R - G modulo 256"""
    if pix == "bgr0":
        p = [p[0][..., 1], p[0][..., 0], p[0][..., 2]]
    return [p[0], p[1] - p[0] + _H, p[2] - p[0] + _H] if pix in ("gbrp", "bgr0") else p


def _from_coder(pix, p):
    if pix not in ("gbrp", "bgr0"):
        return list(p)
    g, b, r = p[0], p[1] + p[0] + _H, p[2] + p[0] + _H
    return [g, b, r] if pix == "gbrp" else [np.stack([b, g, r, np.zeros_like(g)], -1)]


def _open(path):
    av = _av()
    f = av.open(os.fspath(path))
    if len(f.streams) != 1 or len(f.streams.video) != 1:
        f.close()
        raise _Leave("not a file with one video stream")
    return f, f.streams.video[0]


def _describe(path):
    """what must come back besides the pixels, and the mean bytes of a coded frame"""
    f, s = _open(path)
    with f:
        c = s.codec_context
        sizes = [p.size for p in f.demux(s) if p.size]
        if not sizes:
            raise _Leave("no frames")
        if c.pix_fmt not in FORMATS:
            raise _Leave(f"pixel format {c.pix_fmt}")
        return dict(
            codec=c.name,
            duration=s.duration or 0,
            pix=c.pix_fmt,
            w=c.width,
            h=c.height,
            rate=str(s.average_rate or s.base_rate or 30),
            time_base=str(s.time_base),
            aspect=str(s.sample_aspect_ratio or 0),
            **{k: int(getattr(c, k) or 0) for k in _COLOUR},
        ), sum(sizes) / len(sizes)


def _read(path, info):
    f, s = _open(path)
    with f:
        for x in f.decode(s):
            if (
                (x.format.name, x.width, x.height) != (info["pix"], info["w"], info["h"])
                or x.interlaced_frame
                or x.pts is None
            ):
                raise _Leave("frames of several kinds, interlaced or without a time")
            yield x.pts, _planes(x, FORMATS[info["pix"]][2])


class _Coder:
    """depth: every frame alone, a frame equal to the one before takes no bytes. Camera pictures: DCXV with a keyframe every `gop` frames."""

    def __init__(self, info, gop):
        self.kind, fmt, _ = FORMATS[info["pix"]]
        self.pix = info["pix"]
        self.dcx = _dcx()
        self.last = None
        if self.kind != "depth16":
            self.v = self.dcx.VideoEncoder(info["w"], info["h"], fmt, gop=gop, slices=1 if info["h"] < 200 else 4)

    def __call__(self, planes):
        if self.kind == "dcxv":
            return self.v.encode(*_to_coder(self.pix, planes))[0]
        if self.last is not None and np.array_equal(planes[0], self.last):
            return b""
        self.last = planes[0]
        return self.dcx.encode_depth16(planes[0])


def recode(
    src: str | os.PathLike, dst: str | os.PathLike, gop: int = 10, probe: int = 8, gain: float = 0.97
) -> str | None:
    """Write the video `src` to `dst` when that is smaller and gives the same video back; returns None, or a text that says why not.

    probe: how many frames are tried first; gain: the size, against what the file spends, that they must stay under."""
    tmp, again = f"{os.fspath(dst)}.part", f"{os.fspath(dst)}.check{os.path.splitext(os.fspath(src))[1]}"
    try:
        info, spent = _describe(src)
        if info["codec"] not in _LOSSLESS:
            raise _Leave(f"{info['codec']}: no way to write this codec again without loss")
        code = _Coder(info, gop)
        sizes = []
        for _, p in _read(src, info):
            sizes.append(len(code(p)))
            if len(sizes) == probe:
                break
        if sum(sizes) > gain * spent * len(sizes):
            raise _Leave(
                f"{info['codec']}: already small, its exact pixels would take {sum(sizes) / len(sizes) / spent:.1f} times more"
                if sum(sizes) > 1.05 * spent * len(sizes)
                else f"{info['codec']}: nothing to gain"
            )
        code = _Coder(info, gop)
        pts, sizes, crc = [], [], []
        with open(tmp, "wb") as f:
            f.write(MAGIC)
            for t, p in _read(src, info):
                b = code(p)
                f.write(b)
                pts.append(t)
                sizes.append(len(b))
                crc.append(zlib.crc32(b))
            info.update(kind=code.kind, gop=gop, first=pts[0], steps=np.diff(pts).tolist(), sizes=sizes, crc=crc)
            z = zlib.compress(json.dumps(info).encode(), 9)
            f.write(z + struct.pack("<QI", len(z), zlib.crc32(z)) + MAGIC)
        if os.path.getsize(tmp) >= os.path.getsize(src):
            raise _Leave(f"{info['codec']}: nothing to gain")
        try:
            restore_video(tmp, again)
            same = _same(src, again)
        except (OSError, ValueError, _av().error.FFmpegError, _Leave):
            same = False  # a container or encoder that cannot hold this video
        if not same:
            raise _Leave(f"{info['codec']}: cannot be written again exactly")
        os.replace(tmp, dst)
    except _Leave as e:
        return str(e)
    except ImportError as e:
        return f"kept as it is: {e}"
    except _av().error.FFmpegError as e:
        return f"cannot be read: {e}"
    finally:
        for p in (tmp, again):
            if os.path.exists(p):
                os.remove(p)
    return None


def _same(a, b):
    """two files show the same: size, format, colour description, codec, times, pixels"""
    (x, _), (y, _) = _describe(a), _describe(b)
    if any(x[k] != y[k] for k in x if k not in ("rate", "time_base", "duration")) or Fraction(x["rate"]) != Fraction(
        y["rate"]
    ):
        return False
    p, q = _read(a, x), _read(b, y)
    s, t = Fraction(x["time_base"]), Fraction(y["time_base"])
    for u, v in zip(p, q, strict=True):
        if u[0] * s != v[0] * t or any(not np.array_equal(i, j) for i, j in zip(u[1], v[1], strict=True)):
            return False
    return True


class VideoReader:
    """Any frames of a file made by `recode`. threads: decoding threads for one frame. Safe to share between threads and processes."""

    def __init__(self, path, threads=1):
        self.path = os.fspath(path)
        self.threads = threads
        self._start()
        f = self._file
        f.seek(0, 2)
        size = f.tell()
        tail = len(MAGIC) + 12
        if size < tail + len(MAGIC):
            raise ValueError("not a video file of this package")
        f.seek(size - tail)
        n, crc = struct.unpack("<QI", f.read(12))
        good = f.read() == MAGIC
        f.seek(0)
        if not good or f.read(len(MAGIC)) != MAGIC or n > size - tail - len(MAGIC):
            raise ValueError("not a video file of this package, or cut short")
        f.seek(size - tail - n)
        z = f.read(n)
        if zlib.crc32(z) != crc:
            raise ValueError("damaged video file")
        self.info = json.loads(zlib.decompress(z))
        s = np.array(self.info["sizes"], np.int64)
        self._off = np.r_[0, np.cumsum(s)] + len(MAGIC)
        self._own = np.maximum.accumulate(
            np.where(s > 0, np.arange(len(s)), 0)
        )  # the frame that holds the pixels of a repeated one

    def _start(self):
        self._file = open(self.path, "rb")
        self._lock = threading.Lock()
        self._pid = os.getpid()

    def __getstate__(self):
        d = dict(self.__dict__)
        del d["_file"], d["_lock"]
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        self._start()

    def close(self):
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def __len__(self) -> int:
        return len(self.info["sizes"])

    @property
    def pts(self) -> np.ndarray:
        return np.r_[0, np.cumsum(self.info["steps"], dtype=np.int64)] + self.info["first"]

    @property
    def times(self) -> np.ndarray:
        """seconds, one for every frame"""
        if getattr(self, "_times", None) is None:
            self._times = np.array([float(t * Fraction(self.info["time_base"])) for t in self.pts.tolist()])
        return self._times

    def _packet(self, i):
        if self._pid != os.getpid():
            self._start()  # after a fork the file position would be shared
        with self._lock:
            self._file.seek(int(self._off[i]))
            b = self._file.read(int(self._off[i + 1] - self._off[i]))
        if zlib.crc32(b) != self.info["crc"][i]:
            raise ValueError("damaged video file")
        return b

    def _each(self, start, length):
        d, dcx, last = self.info, _dcx(), (None, None)
        if d["kind"] == "depth16":
            for i in range(start, start + length):
                k = int(self._own[i])
                if last[0] != k:
                    last = k, [dcx.decode_depth16(self._packet(k), d["w"], d["h"], threads=self.threads)]
                yield last[1]
            return
        v = dcx.VideoDecoder(d["w"], d["h"], threads=self.threads)
        for i in range(start - start % d["gop"], start + length):
            p = v.decode(self._packet(i))
            if i >= start:
                yield _from_coder(d["pix"], p)

    def frames(self, start: int = 0, length: int | None = None) -> list[np.ndarray]:
        """frames start .. start + length - 1: a list with one array (frames x height x width) for each plane of info["pix"]; depth has one plane"""
        length = len(self) - start if length is None else length
        if start < 0 or length < 1 or start + length > len(self):
            raise IndexError("frames outside the video")
        return [np.stack(p) for p in zip(*self._each(start, length))]


def _frame(d, planes):
    x = _av().VideoFrame(d["w"], d["h"], d["pix"])
    for p, a in zip(x.planes, planes):
        b = np.zeros((p.height, p.line_size), np.uint8)
        a = np.ascontiguousarray(a).view(np.uint8).reshape(p.height, -1)
        b[:, : a.shape[1]] = a
        p.update(b)
    for k in ("color_range", "colorspace"):
        if d[k] and hasattr(x, k):
            setattr(x, k, d[k])
    return x


def frame_of(info, planes, pix):
    """one frame as PyAV would give it in the pixel format `pix`"""
    return planes[0] if pix == info["pix"] and len(planes) == 1 else _frame(info, planes).to_ndarray(format=pix)


def restore_video(src: str | os.PathLike, dst: str | os.PathLike) -> None:
    """Write the video of a file made by `recode` again, with the codec it had, without loss."""
    av = _av()
    with VideoReader(src) as r, av.open(os.fspath(dst), "w") as f:
        d = r.info
        s = f.add_stream(_ENCODER.get(d["codec"], d["codec"]), rate=Fraction(d["rate"]), options=_LOSSLESS[d["codec"]])
        c = s.codec_context
        c.width, c.height, c.pix_fmt = d["w"], d["h"], d["pix"]
        base = Fraction(d["time_base"])
        s.time_base = base
        c.time_base = base
        for k in _COLOUR:
            setattr(c, k, d[k])
        if Fraction(d["aspect"]):
            c.sample_aspect_ratio = Fraction(d["aspect"])
        pts = r.pts.tolist()
        end = pts[0] + d["duration"]
        ends = pts[1:] + [end if end > pts[-1] else pts[-1] + (d["steps"] or [1])[-1]]
        lasts = {t: e - t for t, e in zip(pts, ends)}

        def put(packets):
            for q in packets:
                if q.time_base == base and q.pts in lasts:
                    q.duration = lasts[q.pts]  # mp4 derives the frame rate from it
                f.mux(q)

        for t, planes in zip(pts, r._each(0, len(r))):
            x = _frame(d, planes)
            x.pts = t
            x.time_base = base
            put(s.encode(x))
        put(s.encode(None))
