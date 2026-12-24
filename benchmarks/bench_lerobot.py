"""Samples per second out of a DataLoader: LeRobot on the dataset, then on the packed folder, in turn.    python bench_lerobot.py FOLDER [SECONDS]"""

import sys
import time
import warnings
import logging

warnings.simplefilter("ignore")
logging.disable(logging.WARNING)
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
import mlcodec_robotics.storage  # noqa: F401  registers the format with LeRobot

src, S = sys.argv[1], float((sys.argv + [6])[2])
base = LeRobotDataset("a/b", root=src)


def rate(d, workers, bs=32):
    g = torch.Generator().manual_seed(0)
    it = iter(torch.utils.data.DataLoader(d, batch_size=bs, shuffle=True, generator=g, num_workers=workers))
    next(it)
    n = 0
    t = time.time()
    while time.time() - t < S:
        try:
            n += len(next(it)["index"])
        except StopIteration:
            break
    return n / (time.time() - t)


for policy in [dict(act=ACTConfig, diffusion=DiffusionConfig)[p] for p in sys.argv[3:] or ("act", "diffusion")]:
    kw = dict(delta_timestamps=resolve_delta_timestamps(policy(push_to_hub=False), base.meta), tolerance_s=1e-3)
    d = {k: LeRobotDataset("a/b", root=p, **kw) for k, p in (("LeRobot", src), ("packed", src + "_packed"))}
    v = d["LeRobot"].meta.video_keys
    runs = {k: [] for k in d}
    for i in range(5):
        for k in list(d)[:: 1 if i % 2 else -1]:
            runs[k].append(rate(d[k], 2))
    m = {k: sorted(x)[2] for k, x in runs.items()}
    print(
        f"{policy.__name__:16s} everything      ",
        {k: [round(q, 1) for q in x] for k, x in runs.items()},
        f"medians {m['packed'] / m['LeRobot']:.2f}x",
        flush=True,
    )
    for x in d.values():
        x.reader._query_videos = lambda ts, ep: {}
    n = {k: max(rate(x, 0) for _ in range(2)) for k, x in d.items()}
    print(
        f"{policy.__name__:16s} without video   ",
        {k: round(x, 1) for k, x in n.items()},
        f"{n['packed'] / n['LeRobot']:.2f}x",
        flush=True,
    )
