"""Robo-DM 0.1.0 (pip install robodm) on one picture dataset: size, and are the pictures the same after reading?    python bench_robodm.py REPO COLUMN EPISODES"""

import io
import os
import sys
import tempfile
import time
import glob
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from huggingface_hub import snapshot_download
import robodm

repo, col, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = snapshot_download(repo, repo_type="dataset", allow_patterns=["data/*", "meta/*"])
t = pq.read_table(sorted(glob.glob(d + "/data/**/*.parquet", recursive=True))[0])
ids = t["episode_index"].to_numpy()
t = t.filter(ids < N)
ids = t["episode_index"].to_numpy()
png = [x["bytes"] for x in t[col].to_pylist()]
X = np.stack([np.asarray(Image.open(io.BytesIO(b)).convert("RGB")) for b in png])
S = np.stack(t["observation.state"].to_pylist()).astype(np.float32)
A = np.stack(t["action"].to_pylist()).astype(np.float32)
print(
    f"{repo}, {N} episodes, {len(X)} pictures {X.shape[1:]}; PNG {sum(map(len, png)):,d} bytes; numbers raw {S.nbytes + A.nbytes:,d} bytes"
)
for codec in ("auto", "libx264", "ffv1", "rawvideo"):
    size = 0
    same = worst = 0
    num = True
    t0 = time.time()
    try:
        with tempfile.TemporaryDirectory() as w:
            for e in range(N):
                k = np.flatnonzero(ids == e)
                p = f"{w}/{e}.vla"
                q = robodm.Trajectory(path=p, mode="w", video_codec=codec)
                for j, i in enumerate(k):
                    q.add_by_dict({"image": X[i], "state": S[i], "action": A[i]}, timestamp=j * 100)
                q.close()
                size += os.path.getsize(p)
                y = robodm.Trajectory(path=p, mode="r").load()
                z = np.asarray(y["image"])
                num &= np.array_equal(np.asarray(y["state"]), S[k]) and np.array_equal(np.asarray(y["action"]), A[k])
                if z.shape != X[k].shape:
                    print("  shape", z.shape, X[k].shape)
                    continue
                f = np.abs(z.astype(int) - X[k])
                same += (f.reshape(len(k), -1).max(1) == 0).sum()
                worst = max(worst, f.max())
        print(
            f"  {codec:9s} {size:12,d} bytes  pictures unchanged {same} of {len(X)}, largest error {worst} of 255, numbers unchanged {num}  {time.time() - t0:.0f}s",
            flush=True,
        )
    except Exception as x:
        print(f"  {codec:9s} {type(x).__name__}: {str(x)[:200]}", flush=True)
