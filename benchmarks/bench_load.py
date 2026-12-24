"""Reading speed of whole sets: parquet, the package before (episode after episode) and after (load), in turn, best of 5."""

import json
import os
import sys
import time
import tempfile
from pathlib import Path
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from mlcodec_robotics import Reader, compress
from mlcodec_robotics.lerobot import _load

d = snapshot_download(sys.argv[1], repo_type="dataset", allow_patterns=["data/*", "meta/info.json"])
f = tempfile.mkdtemp() + "/x.mrob"
compress(d, f, skip_other=True)
files = sorted(Path(d, "data").rglob("*.parquet"))
_, _, data, _ = _load(d)
raw = sum(a.nbytes for a in data.values())
names = list(data)
best = {}


def par(t):
    for p in files:
        pq.read_table(p, columns=names, use_threads=t)


def old():
    with Reader(f) as r:
        [r.episode(e) for e in r.episodes]


def new(n, force=0):
    with Reader(f) as r:
        x = r.load(threads=n)
    return x


x = new(None)
assert all(x[k].tobytes() == data[k].tobytes() for k in names)
src = {
    "parquet 1": lambda: par(False),
    "parquet all": lambda: par(True),
    "before": old,
    "now 1": lambda: new(1),
    "now all": lambda: new(None),
    "open": lambda: Reader(f).close(),
}
for _ in range(5):
    for k, g in src.items():
        t = time.perf_counter()
        g()
        best[k] = min(best.get(k, 9e9), time.perf_counter() - t)
print(
    "SPEED",
    json.dumps(
        {
            "set": sys.argv[1],
            "raw": raw,
            "episodes": len(set(data["episode_index"].tolist())),
            "parquet_bytes": sum(p.stat().st_size for p in files),
            "mrob_bytes": os.path.getsize(f),
            "MBps": {k: round(raw / v / 1e6, 1) for k, v in best.items() if k != "open"},
            "open_ms": round(1e3 * best["open"], 1),
        }
    ),
    flush=True,
)
