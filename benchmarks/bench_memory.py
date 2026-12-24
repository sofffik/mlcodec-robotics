"""Memory and opening time of a training loader: LeRobot on the dataset and on the packed folder.    python bench_memory.py FOLDER WORKERS
PSS (memory shared between processes is counted once) of the main process and all workers after 60 batches, minus the same process before the dataset was opened."""

import os
import subprocess
import sys
import time
import psutil

if len(sys.argv) == 3:
    src, w = sys.argv[1:]
    disk = lambda p: sum(os.path.getsize(os.path.join(a, f)) for a, _, n in os.walk(p) for f in n)
    for k, p in (("LeRobot", src), ("packed", src + "_packed")):
        print(
            f"{k:8s} disk {disk(p) / 1e6:8.1f} MB ",
            subprocess.run([sys.executable, __file__, p, w, "one"], capture_output=True, text=True)
            .stdout.strip()
            .split("\n")[-1],
            flush=True,
        )
    sys.exit()
import torch
import warnings
import logging

warnings.simplefilter("ignore")
logging.disable(logging.WARNING)
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import mlcodec_robotics.storage  # noqa: F401  registers the format with LeRobot

pss = lambda: (
    sum(q.memory_full_info().pss for q in [psutil.Process(), *psutil.Process().children(recursive=True)]) / 1e6
)
if __name__ == "__main__":
    root, w = sys.argv[1], int(sys.argv[2])
    a = pss()
    t = time.time()
    d = LeRobotDataset("a/b", root=root, delta_timestamps={"action": [i / 30 for i in range(100)]}, tolerance_s=0.05)
    d.reader._query_videos = lambda ts, ep: {}
    d[0]
    o = time.time() - t
    b = pss()
    it = iter(torch.utils.data.DataLoader(d, batch_size=32, shuffle=True, num_workers=w, persistent_workers=True))
    [next(it) for _ in range(min(60, len(d) // 32))]
    c = pss()
    print(f"open {o:.2f} s, memory after opening {b - a:.0f} MB, with {w} workers {c - a:.0f} MB ({len(d)} rows)")
