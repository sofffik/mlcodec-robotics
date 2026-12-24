"""How far is a training step on stored keys from LeRobot's own one, and how long does the card need to decode them?

    python keys_error.py PACKED KEYS_FOLDER...        folders written by `keys` and moved out of PACKED/mrob; each is put at mrob/keys in turn

Same batches, noise and weights in every way: 4 batches of 32 on a graphics card, one of 4 without. "off by" is the distance between the two
gradients, divided by the length of LeRobot's own. For another dataset: POLICY=... and REN='{"your camera": "camera of the policy"}'.
"""

import json
import os
import sys
import time

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

import mlcodec_robotics.storage  # noqa: F401  tells LeRobot about packed folders
from mlcodec_robotics import frozen
from mlcodec_robotics.keys import Keys

SO101 = {
    "observation.images.up": "observation.images.camera1",
    "observation.images.side": "observation.images.camera2",
}
root, folders = sys.argv[1], sys.argv[2:]
card = torch.cuda.is_available()
device, batch, batches = ("cuda", 32, 4) if card else ("cpu", 4, 1)
rename = json.loads(os.environ["REN"]) if "REN" in os.environ else SO101
name = os.environ.get("POLICY", "lerobot/smolvla_base")
policy = SmolVLAPolicy.from_pretrained(name).to(device)
policy.train()
cfg = policy.config
cfg.device = device
trained = [p for p in policy.parameters() if p.requires_grad]


def data(stored):
    frozen.served.clear()
    frozen.wanted = stored
    meta = LeRobotDataset("a/b", root=root).meta
    times = {"action": [i / meta.fps for i in range(cfg.chunk_size)], **{k: [0] for k in meta.camera_keys}}
    return LeRobotDataset("a/b", root=root, delta_timestamps=times)


def prepare(d):
    norm = {
        "stats": d.meta.stats,
        "features": {**cfg.input_features, **cfg.output_features},
        "norm_map": cfg.normalization_mapping,
    }
    change = {
        "rename_observations_processor": {"rename_map": rename},
        "device_processor": {"device": device},
        "normalizer_processor": norm,
    }
    return make_pre_post_processors(
        cfg, pretrained_path=name, dataset_stats=d.meta.stats, preprocessor_overrides=change
    )[0]


def steps(d):
    f, out = prepare(d), []
    for i, rows in enumerate(picked):
        b = f(torch.utils.data.default_collate([d[int(k)] for k in rows]))
        torch.manual_seed(i)
        policy.zero_grad(set_to_none=True)
        loss, _ = policy.forward(b)
        loss.backward()
        out.append((loss.item(), torch.cat([p.grad.float().ravel() for p in trained if p.grad is not None]).cpu()))
    return out


def show(what, d):
    now = steps(d)
    off = " ".join(f"{100 * ((g - h).norm() / h.norm()).item():5.2f}" for (_, g), (_, h) in zip(now, own, strict=True))
    loss = " ".join(f"{100 * (a / b - 1):+.3f}" for (a, _), (b, _) in zip(now, own, strict=True))
    print(f"{what:22s} gradient off by {off} %   loss {loss} %", flush=True)


def wait():
    if card:
        torch.cuda.synchronize()


features = f"{root}/mrob/features"
if os.path.isdir(features):
    os.rename(features, features + ".off")
try:
    d = data(False)
    order = np.random.default_rng(9).permutation(len(d))
    picked = [order[i * batch : (i + 1) * batch] for i in range(batches)]
    own = steps(d)
    frozen.speed_up(policy)
    show("exact, faster pass", d)
    for folder in folders:
        os.rename(folder, f"{root}/mrob/keys")
        try:
            d = data(True)
            frozen.speed_up(policy)
            show(os.path.basename(folder), d)
            keys = Keys(root)
            x = keys.rows(next(iter(keys.info["cameras"])), picked[0])[:, 1:].to(device)
            live = keys.tables(x.device)[1]
            keys.unpack(x, live)
            x = x.repeat(2, 1)
            wait()
            t = time.time()
            for _ in range(10):
                keys.unpack(x, live)
            wait()
            ms = 100 * (time.time() - t)
            tables = os.path.getsize(f"{root}/mrob/keys/tables.npz") / 1e6
            print(
                f"   {keys.info['bytes'] / 1e6:.3f} MB a frame, tables {tables:.0f} MB, written error {keys.info['error']:.4f}, unpacking {len(x)} rows {ms:.1f} ms",
                flush=True,
            )
        finally:
            os.rename(f"{root}/mrob/keys", folder)
finally:
    if os.path.isdir(features + ".off"):
        os.rename(features + ".off", features)
