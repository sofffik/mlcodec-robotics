"""Ready-made lossless picture codecs, each picture alone, against the shipped PNG and DCXV.    python bench_pictures.py REPO COLUMN COUNT
Speed: pictures per second into a numpy array, one thread, the best of 3 passes, in turn on one machine. Every picture is compared after decoding."""

import io
import sys
import time
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from huggingface_hub import HfApi, hf_hub_download
import imagecodecs as ic

repo, col, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
name = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith("data/"))[0]
png = [
    x["bytes"]
    for x in next(pq.ParquetFile(hf_hub_download(repo, name, repo_type="dataset")).iter_batches(N, columns=[col]))
    .column(0)
    .to_pylist()
]
X = [np.asarray(Image.open(io.BytesIO(b)).convert("RGB")) for b in png]


def webp(m):
    def f(x):
        b = io.BytesIO()
        Image.fromarray(x).save(b, "WEBP", lossless=True, method=m, quality=100 if m > 4 else 50, exact=True)
        return b.getvalue()

    return f


pil = lambda b: np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))
C = {
    "PNG as shipped": (None, pil),
    "WebP m4": (webp(4), pil),
    "WebP m6": (webp(6), pil),
    "QOI": (ic.qoi_encode, ic.qoi_decode),
}
for e in (1, 3, 7):
    C[f"JPEG XL e{e}"] = (
        lambda x, e=e: ic.jpegxl_encode(x, lossless=True, effort=e, numthreads=1),
        lambda b: ic.jpegxl_decode(b, numthreads=1),
    )
Z = {}
T = {}
for k, (enc, dec) in C.items():
    t = time.time()
    Z[k] = png if enc is None else [enc(x) for x in X]
    T[k] = time.time() - t
    assert all(np.array_equal(dec(b), x) for b, x in zip(Z[k], X)), k
S = {k: 9e9 for k in C}
for _ in range(3):
    for k, (_, dec) in C.items():
        t = time.perf_counter()
        [dec(b) for b in Z[k]]
        S[k] = min(S[k], time.perf_counter() - t)
base = sum(map(len, png))
print(f"{repo} {len(X)} pictures {X[0].shape}")
for k in C:
    n = sum(map(len, Z[k]))
    print(
        f"  {k:15s} {n:12,d} bytes {100 * n / base - 100:+6.1f} %   decode {len(X) / S[k]:7.0f}/s   encode {len(X) / max(T[k], 1e-9):6.0f}/s",
        flush=True,
    )
