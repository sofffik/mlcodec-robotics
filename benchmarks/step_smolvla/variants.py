"""One real training step of SmolVLA on a real batch, variants in turn. python variants.py PACKED BATCH ROUNDS [cpu]"""

import contextlib
import statistics
import sys
import time

import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from mlcodec_robotics import frozen

root, B, R = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
dev = sys.argv[4] if len(sys.argv) > 4 else "cuda"
ren = {"observation.images.up": "observation.images.camera1", "observation.images.side": "observation.images.camera2"}
policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").to(dev)
policy.train()
cfg = policy.config
ds = LeRobotDataset("a/b", root=root, delta_timestamps={"action": [i / 30 for i in range(cfg.chunk_size)]})
pre, _ = make_pre_post_processors(
    cfg,
    pretrained_path="lerobot/smolvla_base",
    dataset_stats=ds.meta.stats,
    preprocessor_overrides={
        "rename_observations_processor": {"rename_map": ren},
        "device_processor": {"device": dev},
        "normalizer_processor": {
            "stats": ds.meta.stats,
            "features": {**cfg.input_features, **cfg.output_features},
            "norm_map": cfg.normalization_mapping,
        },
    },
)


def batch(rows):
    return pre({k: v for k, v in torch.utils.data.default_collate([ds[i] for i in rows]).items()})


rows = torch.randperm(len(ds), generator=torch.Generator().manual_seed(3))[:B].tolist()
pics = batch(rows)
toks = pics["observation.language.attention_mask"].sum(1)
print(
    "tokens of text",
    toks.min().item(),
    toks.max().item(),
    "of",
    pics["observation.language.tokens"].shape[1],
    {k: (tuple(v.shape), str(v.dtype)) for k, v in pics.items() if torch.is_tensor(v)},
    flush=True,
)
m = policy.model
w = m.vlm_with_expert
whole = (w.forward, m.embed_prefix, policy.prepare_images, w.embed_image)
with torch.no_grad():
    im, _ = policy.prepare_images(pics)
    feats = {k: w.embed_image(x) for k, x in zip([k for k in cfg.image_features if k in pics], im)}
fb = {**pics, **feats}
frozen.speed_up(policy)
fast = (w.forward, m.embed_prefix, policy.prepare_images, w.embed_image)
if not hasattr(w, "mrob_whole"):
    raise SystemExit("not frozen")
plain_prefix, plain_trained = frozen._prefix, frozen._trained
saved = {}


def prefix_kv(w, h, mask, pos):
    if "kv" not in saved:
        saved["kv"] = plain_prefix(w, h, mask, pos)
    return saved["kv"]


fast_trained = {}


def compiled(mode):
    if mode not in fast_trained:
        fast_trained[mode] = torch.compile(plain_trained, dynamic=False)
    return fast_trained[mode]


torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True  # as LeRobot's training script does


def use(v):
    parts = v.split("+")
    w.forward, m.embed_prefix, policy.prepare_images, w.embed_image = whole if parts[0] == "plain" else fast
    saved.clear()
    frozen._prefix = prefix_kv if "kv" in parts else plain_prefix
    frozen._trained = compiled("a") if "compile" in parts else plain_trained
    b = fb if parts[0] == "features" else pics
    if "short" in parts:
        n = int(b["observation.language.attention_mask"].sum(1).max())
        b = {**b, **{k: b[k][:, :n] for k in ("observation.language.tokens", "observation.language.attention_mask")}}
    return b, (torch.autocast(dev, torch.bfloat16) if "amp" in parts else contextlib.nullcontext())


params = [p for p in policy.parameters() if p.requires_grad]
start = [p.detach().clone() for p in params]
print("trained numbers", sum(p.numel() for p in params), {str(p.dtype) for p in params}, flush=True)


def sync():
    torch.cuda.synchronize() if dev == "cuda" else None


base = ["plain", "pass", "features"]
gpu = ["plain+amp", "plain+amp+fused", "features+fused", "features+kv"]
print("== same weights, noise and times: loss, gradient norm")
ref = None
for v in base + (gpu if dev == "cuda" else []):
    b, ctx = use(v)
    torch.manual_seed(5)
    policy.zero_grad(set_to_none=True)
    with ctx:
        loss, _ = policy.forward(dict(b))
    loss.backward()
    g = torch.sqrt(sum(p.grad.double().square().sum() for p in params if p.grad is not None)).item()
    l = loss.item()
    ref = ref or (l, g)
    print(f"{v:42s} {l:.6f} ({100 * (l / ref[0] - 1):+.3f} %)  {g:.4f} ({100 * (g / ref[1] - 1):+.3f} %)", flush=True)
res = {}
for _ in range(R):
    for v in base + (gpu if dev == "cuda" else []):
        with torch.no_grad():
            [p.copy_(q) for p, q in zip(params, start)]
        b, ctx = use(v)
        opt = torch.optim.AdamW(params, lr=1e-5, fused=True if "fused" in v else None)
        T = []
        policy.zero_grad(set_to_none=True)
        if dev == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        n = 8 if dev == "cuda" else 3
        try:
            for _ in range(n):
                sync()
                t = time.perf_counter()
                with ctx:
                    loss, _ = policy.forward(dict(b))
                sync()
                t1 = time.perf_counter()
                loss.backward()
                sync()
                t2 = time.perf_counter()
                torch.nn.utils.clip_grad_norm_(params, 10)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sync()
                T.append((time.perf_counter() - t, t1 - t, t2 - t1, time.perf_counter() - t2))
            a = [statistics.median(x[k] for x in T[2 if n > 3 else 1 :]) for k in range(4)]
            mem = torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else 0
        except torch.OutOfMemoryError:
            a, mem = [float("nan")] * 4, -1
        res.setdefault(v, []).append((a, mem))
        del opt
p0 = min(x[0][0] for x in res["plain"])
print("== ms a step: whole, forward, backward, optimizer; GB; times faster than plain")
for v, x in res.items():
    a, mem = min(x, key=lambda q: q[0][0])
    print(
        f"{v:42s} "
        + " ".join(f"{1e3 * q:7.1f}" for q in a)
        + f" {mem:6.2f} {p0 / a[0]:6.2f}x   rounds "
        + " ".join(f"{1e3 * q[0][0]:.0f}" for q in x),
        flush=True,
    )
