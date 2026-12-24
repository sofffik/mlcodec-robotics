"""Where does the time go when a training sample is read from mp4?    python bench_video.py FOLDER [SIZE]
One thread, random single frames, the median of 60. Then the same frames from ready-made stores: the decoded frame at full size and at the size a model
takes (SIZE, default 224), as raw memory-mapped bytes, lossless WebP, and JPEG 95 (with loss)."""

import glob
import io
import os
import sys
import tempfile
import time
import av
import numpy as np
from PIL import Image

f = sorted(glob.glob(sys.argv[1] + "/videos/**/*.mp4", recursive=True))[0]
S = int((sys.argv + [224])[2])
r = np.random.default_rng(0)


def med(g, n=60):
    g()
    T = []
    [T.append((lambda t: (g(), time.perf_counter() - t)[1])(time.perf_counter())) for _ in range(n)]
    return 1000 * float(np.median(T))


c = av.open(f)
s = c.streams.video[0]
s.codec_context.thread_count = 1
fps = float(s.average_rate)
N = int(s.duration * s.time_base * fps) - 2
key = [p.is_keyframe for _, p in zip(range(300), c.demux(s))]
print(
    f"{os.path.relpath(f, sys.argv[1])}: {s.codec_context.name} {s.width}x{s.height}, {N} frames, a keyframe every {len(key) / max(sum(key), 1):.1f} frames, {os.path.getsize(f) / N / 1000:.1f} kB a frame"
)


def one(i, rgb=True):
    t = int(i / fps / s.time_base)
    c.seek(t, stream=s)
    for x in c.decode(s):
        if x.pts >= t - 1:
            return x.to_ndarray(format="rgb24") if rgb else x


print(
    f"  PyAV, one random frame: decode {med(lambda: one(int(r.integers(N)), False)):.2f} ms, with conversion to RGB {med(lambda: one(int(r.integers(N)))):.2f} ms"
)
from torchcodec.decoders import VideoDecoder

d = VideoDecoder(f, seek_mode="approximate", num_ffmpeg_threads=1)
print(f"  torchcodec, as LeRobot reads: {med(lambda: d.get_frame_at(int(r.integers(N)))):.2f} ms")
X = [one(int(i)) for i in r.integers(0, N, 60)]
h, w = X[0].shape[:2]
k = S / max(h, w)
for name, Y in (
    (f"full {w}x{h}", X),
    (f"{S}", [np.asarray(Image.fromarray(x).resize((round(w * k), round(h * k)), Image.BILINEAR)) for x in X]),
):
    a = np.stack(Y)
    p = tempfile.mktemp()
    a.tofile(p)
    m = np.memmap(p, np.uint8, "r", shape=a.shape)
    out = [f"raw {a[0].nbytes / 1000:.0f} kB {med(lambda: np.array(m[int(r.integers(60))])):.2f} ms"]
    for q, kw in (("WEBP", dict(lossless=True, method=4, quality=50)), ("JPEG", dict(quality=95))):
        B = []
        for y in Y:
            b = io.BytesIO()
            Image.fromarray(y).save(b, q, **kw)
            B.append(b.getvalue())
        out.append(
            f"{q} {np.mean([len(b) for b in B]) / 1000:.0f} kB {med(lambda: np.asarray(Image.open(io.BytesIO(B[int(r.integers(60))])))):.2f} ms"
        )
    print(f"  store {name}: " + ", ".join(out))
    del m
    os.remove(p)
