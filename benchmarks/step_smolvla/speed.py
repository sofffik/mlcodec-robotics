"""Time of one training step of SmolVLA (default recipe), variants in turn, twice: pictures as LeRobot gives them (uint8 480x640 on the CPU), forward, backward, clip, AdamW.

    python benchmarks/step_smolvla/speed.py BATCH CAMERAS        needs an NVIDIA GPU; prints the line STEP of results/smolvla

This is the prototype that decided what was built: `split` became mlcodec_robotics/frozen.py, `kv` (stored keys and values) was not built.
"+" is with PyTorch's attention kernel."""

import sys
import time
import json
import statistics
import torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
import split

B, cams, dev = int(sys.argv[1]), int(sys.argv[2]), "cuda"
torch.manual_seed(0)
p = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").to(dev)
p.train()
m = p.model
w = m.vlm_with_expert
c = p.config
keys = list(c.image_features)[:cams]
g = torch.Generator().manual_seed(1)
base = {
    "observation.state": torch.randn(B, 6, generator=g),
    "action": torch.randn(B, c.chunk_size, 6, generator=g),
    "observation.language.tokens": torch.randint(5, 40000, (B, 14), generator=g),
    "observation.language.attention_mask": torch.ones(B, 14, dtype=torch.bool),
}
pics = {k: torch.randint(0, 256, (B, 3, 480, 640), dtype=torch.uint8, generator=g).pin_memory() for k in keys}
opt = torch.optim.AdamW([q for q in p.parameters() if q.requires_grad], lr=1e-5, fused=True)
ps = [q for q in p.parameters() if q.requires_grad]
plain_prep, plain_embed, plain_fwd, plain_pre = p.prepare_images, w.embed_image, w.forward, m.embed_prefix
with torch.no_grad():
    im, ms = p.prepare_images({k: v.to(dev) for k, v in pics.items()})
    feats = [w.embed_image(x).cpu().pin_memory() for x in im]
print(
    "features per picture",
    tuple(feats[0].shape[1:]),
    feats[0].dtype,
    "bytes",
    feats[0][0].numel() * 2,
    "trained tensors",
    len(ps),
    flush=True,
)


def quick(mask, B, hd, q, k, v):
    """the same attention through PyTorch's kernel, in float32; masked places get the lowest number, as in the original, so that rows without any allowed place stay finite"""
    g = w.num_attention_heads // w.num_key_value_heads
    t = v.dtype
    k, v = (x.repeat_interleave(g, 2).float().transpose(1, 2) if g > 1 else x.float().transpose(1, 2) for x in (k, v))
    m = torch.zeros(mask.shape, device=mask.device).masked_fill_(~mask, torch.finfo(torch.float32).min)[:, None]
    return (
        torch.nn.functional.scaled_dot_product_attention(q.float().transpose(1, 2), k, v, attn_mask=m)
        .transpose(1, 2)
        .reshape(B, -1, w.num_attention_heads * hd)
        .to(t)
    )


eager = w.eager_attention_forward


def setup(v):
    w.eager_attention_forward = quick if v.endswith("+") else eager
    v = v.rstrip("+")
    p.prepare_images, w.embed_image, w.forward, m.embed_prefix = plain_prep, plain_embed, plain_fwd, plain_pre
    w.frozen_tokens = 0
    w.given_kv = None
    if v != "original":
        split.install(p)
    if v in ("features", "kv"):
        p.prepare_images = lambda b: (
            [b["f%d" % i] for i in range(cams)],
            [torch.ones(B, dtype=torch.bool, device=dev)] * cams,
        )
        w.embed_image = lambda x: x


kv = None


def step(v):
    v = v.rstrip("+")
    b = {k: x.to(dev, non_blocking=True) for k, x in base.items()}
    if v in ("features", "kv"):
        b |= {"f%d" % i: f.to(dev, non_blocking=True) for i, f in enumerate(feats)}
    else:
        b |= {k: x.to(dev, non_blocking=True) for k, x in pics.items()}
    if v == "kv":
        w.given_kv = kv
    l, _ = p.forward(b)
    l.backward()
    torch.nn.utils.clip_grad_norm_(ps, 10)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return l


res = {}
for _ in range(2):
    for v in ("original", "original+", "split", "split+", "features", "features+", "kv+"):
        torch.cuda.empty_cache()
        setup(v)
        if v == "kv+" and kv is None:
            keep = split.frozen_prefix
            grab = []
            split.frozen_prefix = lambda *a: grab.append(keep(*a)) or grab[-1]
            w.given_kv = None
            step("features")
            split.frozen_prefix = keep
            kv = grab[0]
        torch.cuda.reset_peak_memory_stats()
        T = []
        try:
            for _i in range(10 if B > 16 else 14):
                torch.cuda.synchronize()
                t = time.perf_counter()
                step(v)
                torch.cuda.synchronize()
                T.append(time.perf_counter() - t)
            res.setdefault(v, []).append(round(1e3 * statistics.median(T[3:]), 1))
            mem = torch.cuda.max_memory_allocated() / 1e9
        except torch.OutOfMemoryError:
            res.setdefault(v, []).append(None)
            mem = -1
            opt.zero_grad(set_to_none=True)
        res[v + " GB"] = round(mem, 2)
loss = {}
for v in ("original", "original+", "split", "split+", "features", "features+"):
    setup(v)
    torch.manual_seed(5)
    opt.zero_grad(set_to_none=True)
    vv = v.rstrip("+")
    b = {k: x.to(dev) for k, x in base.items()}
    b |= (
        {"f%d" % i: f.to(dev) for i, f in enumerate(feats)}
        if vv == "features"
        else {k: x.to(dev) for k, x in pics.items()}
    )
    try:
        l, _ = p.forward(b)
        l.backward()
        gn = torch.sqrt(sum(q.grad.double().square().sum() for q in ps if q.grad is not None)).item()
        loss[v] = (round(l.item(), 6), round(gn, 4))
    except torch.OutOfMemoryError:
        loss[v] = None
    opt.zero_grad(set_to_none=True)
print("SAME loss and gradient norm, same weights and noise:", json.dumps(loss), flush=True)
b = min(x for x in res["original"] if x) if any(res["original"]) else None
print(
    "STEP",
    json.dumps(
        {
            "gpu": torch.cuda.get_device_name(0),
            "batch": B,
            "cameras": cams,
            **res,
            "times faster": {
                v: round(b / min(x for x in res[v] if x), 2)
                for v in ("original+", "split", "split+", "features", "features+", "kv+")
            }
            if b
            else None,
        }
    ),
    flush=True,
)
