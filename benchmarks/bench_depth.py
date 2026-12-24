"""Raw 16-bit depth of cameras: size and speed of lossless coders, every output decoded and compared. A measurement only.

    python bench_depth.py OUT.json SET [FRAMES]        SET: a key of SETS or synthetic        needs imagecodecs, av, zstandard, dcx, a C compiler

Two clips of FRAMES (100) frames in a row per camera, one thread, everything in this process, coders take turns, best of 3 rounds (one round
for coders that need over 20 s). Every frame is coded alone; "d16 warm" starts from what the first frame of the clip taught, "d16 clip" also
stores a frame equal to the one before as a reference. dcx: float32, as published; dcx integers: the same coder given the bits of integers.
x265 after LeRobot's rounding to 12 bits is LOSSY: its line gives the size and the error in millimetres instead.
"""

import ctypes
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
import numpy as np
import zstandard
import imagecodecs
import av
import dcx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "research", "depth16")]
import d16

SETS = {
    "derek": "DerekLX/lerobot_derek_depth",
    "robodojo": "se3labs/real-robodojo-teleop-500",
    "digit3a": "kelvinzhaozg/digit3a_hardware_box_pickup_dataset_rgbd",
    "outdoor": "lerobot/outdoor-depth",
    "g1": "dhruv1672/crossbot-g1-tray-delivery-rgbd",
    "realsense": "msmandelbrot/test_realsense",
    "oak": "princep/so101-oak-rgbd-03_20260503_225949",
}
VIDEO = {
    "robodojo": (("wrist_left_depth", "topdown_depth"), (0, 1)),
    "oak": (("oak_depth",), (0,)),
}  # FFV1 gray16 already: cameras, files


def load(name, most=100):
    """{camera: [clip n x h x w uint16, ...]}, revision, bytes as shipped per camera"""
    if name == "synthetic":
        r = np.random.default_rng(0)
        y, x = np.mgrid[:120, :160]
        a = np.stack([900 + 3 * x + 5 * y + 4 * t + r.integers(-2, 3, x.shape) for t in range(8)]).astype(np.uint16)
        a[:, 30:50, 40:90] = 0
        a[3, 0, 0] = 65535
        return {"made up": [a, a[::-1].copy()]}, None, {}
    from huggingface_hub import HfApi

    repo = SETS[name]
    if name not in VIDEO:
        from PIL import Image
        from bench_frames import frames

        cols, sha = frames(repo, most, only="depth")
        out = {}
        ship = {}
        for c, eps in cols.items():
            x = [np.stack([np.asarray(Image.open(io.BytesIO(b))) for b in e]) for e in eps]
            if x[0].ndim == 3 and x[0].dtype.kind in "ui" and x[0].dtype.itemsize > 1:
                assert max(a.max() for a in x) < 65536 and min(a.min() for a in x) >= 0
                out[c] = [a.astype(np.uint16) for a in x]
                ship[c] = sum(map(len, sum(eps, [])))
        return out, sha, ship
    sha = HfApi().dataset_info(repo).sha
    out = {}
    ship = {}
    cams, files = VIDEO[name]
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    for c in cams:
        for part in files:
            k = f"observation.images.{c}"
            n = 0
            f = []
            path = fs.glob(f"datasets/{repo}@{sha}/videos/{k}/chunk-000/file-{part:03d}.*")[0]
            with fs.open(path, "rb", block_size=1 << 23) as h, av.open(h) as v:  # reads only what is needed
                assert (
                    v.streams.video[0].codec_context.name == "ffv1"
                    and v.streams.video[0].codec_context.pix_fmt == "gray16le"
                )
                for p in v.demux(video=0):
                    if len(f) >= most * (3 - len(files)):
                        break
                    n += p.size
                    f += [g.to_ndarray(format="gray16le") for g in p.decode()]
            f = [f[i : i + most] for i in range(0, len(f), most)]
            out.setdefault(k, []).extend(np.stack(c) for c in f if len(c) == most)
            ship[k] = ship.get(k, 0) + n
    return out, sha, ship


class Video:
    def __init__(s, name, pix, opt):
        s.name, s.pix, s.opt = name, pix, opt

    def enc(s, x):
        c = av.CodecContext.create(s.name, "w")
        c.height, c.width = x.shape[1:]
        c.pix_fmt = s.pix
        c.time_base = Fraction(1, 30)
        c.framerate = Fraction(30)
        c.options = s.opt
        c.thread_count = 1
        p = []
        for i, a in enumerate(x):
            f = av.VideoFrame.from_ndarray(a, format=s.pix)
            f.pts = i
            p += c.encode(f)
        p += c.encode(None)
        s.head = c.extradata
        return [bytes(q) for q in p]

    def dec(s, p, shape):
        c = av.CodecContext.create({"libx265": "hevc"}.get(s.name, s.name), "r")
        c.thread_count = 1
        c.height, c.width = shape[1:]
        c.pix_fmt = s.pix
        c.extradata = s.head
        f = []
        for q in p:
            f += c.decode(av.Packet(q))
        return np.stack([g.to_ndarray(format=s.pix) for g in f + c.decode(None)])


def rvl():
    d = tempfile.mkdtemp()
    so = os.path.join(d, "rvl.dll" if os.name == "nt" else "rvl.so")
    cc = [sys.executable, "-m", "ziglang", "cc"] if os.name == "nt" else ["cc"]
    subprocess.run([*cc, "-O3", "-shared", "-fPIC", os.path.join(HERE, "rvl.c"), "-o", so], check=True)
    l = ctypes.CDLL(so)
    l.rvl_encode.restype = ctypes.c_int64
    P = ctypes.c_void_p

    def e(a):
        o = np.empty(a.size + 8, np.uint32)
        n = l.rvl_encode(P(a.ctypes.data), ctypes.c_int64(a.size), P(o.ctypes.data))
        return o[: n // 4].tobytes()

    def g(b, s):
        o = np.empty(s, np.uint16)
        l.rvl_decode(ctypes.c_char_p(b + bytes(8)), P(o.ctypes.data), ctypes.c_int64(o.size))
        return o

    return e, g


def coders():
    each = lambda e, d: (lambda x: [e(a) for a in x], lambda p, s: np.stack([d(b, s[1:]) for b in p]))
    f = Video("ffv1", "gray16le", {"level": "3", "g": "1", "coder": "range_tab", "context": "1", "slices": "4"})
    z = zstandard.ZstdCompressor(19)
    u = zstandard.ZstdDecompressor()
    split = lambda a: a.view(np.uint8).reshape(-1, 2).T.tobytes()
    join = lambda b, s: np.frombuffer(b, np.uint8).reshape(2, -1).T.copy().view(np.uint16).reshape(s)
    bits = lambda a: np.ascontiguousarray(a.astype(np.uint32)).view(np.float32)
    warm = lambda x: (lambda s: [s[0]] + [d16.encode(a, start=s[1]) for a in x[1:]])(d16.encode(x[0], learn=True))

    def cool(p, s):
        a, m = d16.decode(p[0], s[1:], learn=True)
        return np.stack([a] + [d16.decode(b, s[1:], start=m) for b in p[1:]])

    return {
        "d16": each(d16.encode, lambda b, s: d16.decode(b, s)),
        "d16 warm": (warm, cool),
        "d16 clip": (d16.encode_clip, lambda p, s: d16.decode_clip(p, s[1:])),
        "dcx integers": each(
            lambda a: dcx.encode_depth(bits(a)),
            lambda b, s: dcx.decode_depth(b, s[1], s[0]).view(np.uint32).astype(np.uint16),
        ),
        "dcx": each(
            lambda a: dcx.encode_depth(a.astype(np.float32)),
            lambda b, s: dcx.decode_depth(b, s[1], s[0]).astype(np.uint16),
        ),
        "rvl": each(*rvl()),
        "ffv1 gray16": (f.enc, f.dec),
        "zstd 19": each(
            lambda a: z.compress(a.tobytes()), lambda b, s: np.frombuffer(u.decompress(b), np.uint16).reshape(s)
        ),
        "split+zstd 19": each(lambda a: z.compress(split(a)), lambda b, s: join(u.decompress(b), s)),
        "png16": each(lambda a: imagecodecs.png_encode(a, level=6), lambda b, s: imagecodecs.png_decode(b)),
        **{
            f"jpeg xl effort {k}": each(
                lambda a, k=k: imagecodecs.jpegxl_encode(a, lossless=True, effort=k, numthreads=1),
                lambda b, s: imagecodecs.jpegxl_decode(b, numthreads=1).reshape(s),
            )
            for k in (1, 7)
        },
    }


def lerobot12(x):
    """LeRobot's depth_utils: log rounding to 12 bits over 0.01-10 m with shift 3.5 m, and back to whole mm"""
    lo, hi = np.log(3510.0), np.log(13500.0)
    q = (
        np.rint((np.log(x.astype(np.float32) + np.float32(3500)) - lo) / (hi - lo) * 4095)
        .clip(0, 4095)
        .astype(np.uint16)
    )
    return q, lambda q: np.rint(np.clip(np.exp(q.astype(np.float64) * (hi - lo) / 4095 + lo) - 3500, 10, 10000)).astype(
        np.uint16
    )


def low(x):
    v = int(np.bitwise_or.reduce(x.ravel()))
    return (v & -v).bit_length() - 1


def main(out, name, most=100):
    a = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    for x in (a, np.random.default_rng(1).permutation(a.ravel()).reshape(256, 256)):
        assert np.array_equal(dcx.decode_depth(dcx.encode_depth(x.astype(np.float32)), 256, 256).astype(np.uint16), x)
    print("dcx: all 65,536 values of uint16 come back exactly, in order and shuffled", flush=True)
    clips, sha, ship = load(name, int(most))
    res = dict(
        set=SETS.get(name, name),
        revision=sha,
        cpu=next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "")
        if os.path.exists("/proc/cpuinfo")
        else "",
        cameras={},
    )
    for cam, eps in clips.items():
        raw = sum(x.nbytes for x in eps)
        r = res["cameras"][cam] = dict(
            shapes=[x.shape for x in eps],
            raw=raw,
            shipped=ship.get(cam),
            repeated_frames=int(sum((x[1:] == x[:-1]).all((1, 2)).sum() for x in eps)),
            zeros=round(float(np.mean([(x == 0).mean() for x in eps])), 4),
            max=int(max(x.max() for x in eps)),
            low_bits_unused=min(low(x) for x in eps if x.any()),
            lossless={},
        )
        C = coders()
        T = {}
        for _ in range(3):
            for k, (e, d) in C.items():
                if k in T and T[k][1] + T[k][2] > 20:
                    continue
                n = 0
                te = td = 0
                for x in eps:
                    t = time.perf_counter()
                    p = e(x)
                    te += time.perf_counter() - t
                    t = time.perf_counter()
                    y = d(p, x.shape)
                    td += time.perf_counter() - t
                    n += sum(map(len, p))
                    assert y.dtype == np.uint16 and np.array_equal(x, y), k
                o = T.get(k, (0, 9e9, 9e9))
                T[k] = (n, min(te, o[1]), min(td, o[2]))
        for k, (n, te, td) in sorted(T.items(), key=lambda v: v[1][0]):
            r["lossless"][k] = dict(
                bytes=n,
                percent_of_raw=round(100 * n / raw, 2),
                encode_MBps=round(raw / te / 1e6, 1),
                decode_MBps=round(raw / td / 1e6, 1),
            )
        v = Video(
            "libx265",
            "gray12le",
            {"x265-params": "lossless=1:log-level=none:pools=1:frame-threads=1", "preset": "medium", "g": "2"},
        )
        n = 0
        E = []
        Z = 0
        te = 0
        for x in eps:
            t = time.perf_counter()
            q, back = lerobot12(x)
            p = v.enc(q)
            te += time.perf_counter() - t
            n += sum(map(len, p))
            assert np.array_equal(v.dec(p, q.shape), q)
            y = back(q)
            m = x > 0
            E.append(np.abs(y[m].astype(int) - x[m].astype(int)))
            Z += int((y[~m] != 0).sum())
        E = np.concatenate(E)
        r["LOSSY: 12 bits + x265"] = dict(
            bytes=n,
            percent_of_raw=round(100 * n / raw, 2),
            encode_MBps=round(raw / te / 1e6, 1),
            error_mm=dict(mean=round(float(E.mean()), 3), p99=float(np.percentile(E, 99)), max=int(E.max())),
            changed_percent=round(100 * float((E > 0).mean()), 1),
            pixels_without_depth_that_became_10_mm=Z,
        )
        print("DEPTH", name, cam, json.dumps(r), flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
