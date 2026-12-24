"""Reading speed of whole files, on an idle machine: how fast do the numbers of a LeRobot set reach memory?

    python bench_speed.py DATASET_DIR [frames.mrof]        the sources take turns, five rounds, best time of each; one core unless noted

parquet    pyarrow reads the numeric columns of the files as shipped        mrob   this package, every episode, checksums on
windows    random batches of 32 windows of 16 rows through EpisodeWindows: preloaded, and decoded for every batch
"""

import json
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from mlcodec_robotics import EpisodeWindows, Reader, compress
from mlcodec_robotics.lerobot import _load

if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    d = sys.argv[1]
    f = os.path.join(tempfile.mkdtemp(), "x.mrob")
    compress(d, f, skip_other=True)
    files = sorted(Path(d, "data").rglob("*.parquet"))
    _, _, data, _ = _load(d)
    raw = sum(a.nbytes for a in data.values())
    names = list(data)

    def parquet():
        for p in files:
            pq.read_table(p, columns=names, use_threads=False)

    def mrob(workers=1):
        with Reader(f) as r:
            if workers == 1:
                [r.episode(e) for e in r.episodes]
            else:
                with ThreadPoolExecutor(workers) as ex:
                    list(ex.map(r.episode, r.episodes))

    cores = os.cpu_count()
    src = {"parquet": parquet, "mrob": mrob, f"mrob, {cores} threads": lambda: mrob(cores)}
    best = {}
    for _ in range(5):
        for k, g in src.items():
            t = time.perf_counter()
            g()
            best[k] = min(best.get(k, 9e9), time.perf_counter() - t)
    out = dict(
        set=os.path.basename(d.rstrip("/")),
        raw=raw,
        parquet_bytes=sum(p.stat().st_size for p in files),
        mrob_bytes=os.path.getsize(f),
        read_MBps={k: round(raw / v / 1e6, 1) for k, v in best.items()},
        batch_ms={},
    )
    r = np.random.default_rng(0)
    for k, kw in (("preloaded", dict(preload=True)), ("decoded", dict(preload=False))):
        s = EpisodeWindows(f, 16, **kw)
        T = []
        for _ in range(60):
            i = r.integers(0, len(s), 32)
            t = time.perf_counter()
            s[i]
            T.append(time.perf_counter() - t)
        out["batch_ms"][k] = round(1e3 * float(np.median(T)), 3)
    print("SPEED", json.dumps(out), flush=True)
