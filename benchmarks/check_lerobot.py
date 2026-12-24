"""Does LeRobot get the same samples from a packed folder as from the dataset?    python check_lerobot.py REPO WORK_FOLDER [SAMPLES]
Every field of every sample is compared bit for bit, with the windows that ACT, Diffusion Policy and pi0.5 ask for by their own configs."""

import os
import random
import shutil
import sys
import time
import warnings

warnings.simplefilter("ignore")
import torch
from huggingface_hub import snapshot_download
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.pi05.configuration_pi05 import PI05Config
import mlcodec_robotics.storage  # noqa: F401  registers the format with LeRobot
from mlcodec_robotics import pack

repo, work, N = sys.argv[1], sys.argv[2], int((sys.argv + [40])[3])
src = f"{work}/{repo.split('/')[-1]}"
out = src + "_packed"
if not os.path.exists(src + "/meta/info.json"):
    snapshot_download(repo, repo_type="dataset", local_dir=src)
if not os.path.exists(out + "/mrob/manifest.json"):
    shutil.rmtree(out, ignore_errors=True)
    t = time.time()
    m = pack(src, out)
    print(f"packed {m['size']:,} -> {m['packed']:,} in {time.time() - t:.0f} s", flush=True)


def same(a, b):
    if isinstance(a, torch.Tensor):
        return (
            isinstance(b, torch.Tensor)
            and a.dtype == b.dtype
            and a.shape == b.shape
            and (a.numpy().tobytes() == b.numpy().tobytes())
        )
    return type(a) is type(b) and a == b


for policy in (None, ACTConfig, DiffusionConfig, PI05Config):
    for eps in (None, [1, 3]):
        base = LeRobotDataset(repo, root=src)
        kw = dict(
            delta_timestamps=resolve_delta_timestamps(policy(push_to_hub=False), base.meta) if policy else None,
            episodes=eps,
            tolerance_s=1e-3,
        )
        a, b = LeRobotDataset(repo, root=src, **kw), LeRobotDataset(repo, root=out, **kw)
        assert len(a) == len(b) and a.num_episodes == b.num_episodes, (len(a), len(b))
        idx = sorted(
            {
                0,
                1,
                len(a) - 1,
                len(a) - 2,
                *random.Random(0).sample(range(len(a)), min(N, len(a)) // (1 if eps is None else 4)),
            }
        )
        bad = set()
        x = a.__getitems__(idx)
        y = b.__getitems__(idx)
        for p, q in zip(x, y):
            if set(p) != set(q):
                bad.add(("fields", *sorted(set(p) ^ set(q))))
            bad |= {
                (
                    k,
                    str(getattr(p[k], "dtype", "")),
                    str(getattr(q[k], "dtype", "")),
                    str(getattr(p[k], "shape", "")),
                    str(getattr(q[k], "shape", "")),
                )
                for k in set(p) & set(q)
                if not same(p[k], q[k])
            }
        print(
            f"{policy.__name__ if policy else 'one row':16s} episodes {'all' if eps is None else eps}: {len(idx)} samples, {len(x[0])} fields",
            "IDENTICAL" if not bad else f"DIFFERENT {sorted(bad)[:6]}",
            flush=True,
        )
