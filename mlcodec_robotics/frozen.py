"""Training a policy whose vision and language model are frozen (SmolVLA as LeRobot trains it), without repeating what never changes.

1. `speed_up(policy)`   The tokens of pictures and text attend neither to the state nor to the actions, and nothing that is trained touches
   them. They run once without gradients; only the state token and the action expert run with gradients. The text is filled up
   to 48 tokens in the published recipe; places that are empty in the whole batch are left out. Same mathematics, same weights trained.
2. `write_features`     What the frozen vision model makes of a picture is the same in every epoch. It is computed once and kept in the packed
   folder; training then reads it instead of decoding video, resizing and running the vision model. Not possible with random changes of the pictures.

    python -m mlcodec_robotics pack DATASET packed
    python -m mlcodec_robotics features packed --policy lerobot/smolvla_base
    python -m mlcodec_robotics train --dataset.root=packed --policy.path=lerobot/smolvla_base ...      # LeRobot's own script and options

Copyright (c) 2026 Sofia Budman.
"""

import hashlib
import json
import os
import shutil
import types
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .dataset import FOLDER

NAME = "features"
TOLERANCE = 0.05  # between the two passes; rounding in bfloat16 stays far below
served: list = []  # readers that give features instead of pictures (filled by storage.PackedReader)
wanted = False  # set by the `train` command
kinds: tuple[str, ...] = ("keys", "features")  # what may be served, the best first


# ---------------------------------------------------------------- the pass through the model
def _rope(x, pos):
    from lerobot.policies.smolvla.smolvlm_with_expert import apply_rope

    return apply_rope(x, pos)


def _joint(w, i):
    return "cross" not in w.attention_mode or (w.self_attn_every_n_layers > 0 and i % w.self_attn_every_n_layers == 0)


def _rest(layer, att, h):
    """what follows the attention in a layer; as in the original, sums keep the type of the layer (bfloat16)"""
    o = layer.self_attn.o_proj(att.to(layer.self_attn.o_proj.weight.dtype))
    o = (o + h).to(o.dtype)
    u = layer.mlp(layer.post_attention_layernorm(o))
    return (u + o).to(u.dtype)


def _qkv(layer, h):
    h = layer.input_layernorm(h)
    s = (*h.shape[:-1], -1, layer.self_attn.head_dim)
    a = layer.self_attn
    h = h.to(a.q_proj.weight.dtype)
    return a.q_proj(h).view(s), a.k_proj(h).view(s), a.v_proj(h).view(s)


def _attend(w, mask, B, hd, q, k, v):
    """the attention of the original through PyTorch's own kernel, in float32 as there. Masked places get the lowest number instead of -inf, also
    as there: a row without any allowed place (padding) stays finite. `mask` None: every place is allowed"""
    g = w.num_attention_heads // w.num_key_value_heads
    t = v.dtype
    k, v = (x.repeat_interleave(g, 2).float().transpose(1, 2) for x in (k, v))
    m = mask
    if mask is not None:
        m = torch.zeros(mask.shape, device=mask.device).masked_fill_(~mask, torch.finfo(torch.float32).min)[:, None]
    return (
        torch.nn.functional.scaled_dot_product_attention(q.float().transpose(1, 2), k, v, attn_mask=m)
        .transpose(1, 2)
        .reshape(B, -1, w.num_attention_heads * hd)
        .to(t)
    )


@torch.no_grad()
def _prefix(w, h, mask, pos):
    """keys and values of the frozen tokens in every layer"""
    vlm, exp = w.get_model_layers([w.get_vlm_model().text_model, w.lm_expert])
    hd = w.vlm.config.text_config.head_dim
    out = []
    for i, layer in enumerate(vlm):
        q, k, v = _qkv(layer, h)
        if _joint(w, i) and exp[i] is not None:
            t = torch.promote_types(q.dtype, exp[i].self_attn.q_proj.weight.dtype)
            q, k, v = q.to(t), k.to(t), v.to(t)
        k = _rope(k, pos)
        out.append((k, v))
        if i + 1 < len(vlm):
            h = _rest(layer, _attend(w, mask, h.shape[0], hd, _rope(q, pos), k, v), h)
    return out


def _forward(w, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, use_cache=None):
    P, w.mrob_tokens = w.mrob_tokens, 0
    if (
        not P
        or use_cache
        or past_key_values is not None
        or inputs_embeds is None
        or inputs_embeds[0] is None
        or inputs_embeds[1] is None
        or not torch.is_grad_enabled()
        or any(p.requires_grad for p in w.vlm.parameters())
    ):
        return w.mrob_whole(
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
        )
    whole = {
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "past_key_values": None,
        "inputs_embeds": inputs_embeds,
        "use_cache": use_cache,
    }
    pre, x = inputs_embeds
    s = pre[:, P:]
    h = pre[:, :P].detach()
    seen = attention_mask[:, :, :P]
    live = seen.any(0).any(0)
    total = P
    if not bool(live.all()):  # nobody attends to these places in the whole batch: the filling after the text
        live = live.nonzero()[:, 0]
        h, P = h[:, live], len(live)
        live = torch.cat([live, torch.arange(pre.shape[1] - s.shape[1], attention_mask.shape[1], device=live.device)])
        attention_mask, position_ids = attention_mask[:, live][:, :, live], position_ids[:, live]
    mask = attention_mask[:, :P, :P]
    places = torch.arange(total, device=h.device) if len(live) == total else live[:P]
    stored, w.mrob_stored = w.mrob_stored, None
    if stored is not None:
        return [None, _trained(w, stored[0].unpack(stored[1], places), s, x, attention_mask, position_ids, P)], None
    kv = _prefix(w, h, None if bool(mask.all()) else mask, position_ids[:, :P])
    if w.mrob_catch:
        from .keys import _Caught

        raise _Caught(kv, places, total)
    out = _trained(w, kv, s, x, attention_mask, position_ids, P)
    if not w.mrob_checked:
        w.mrob_checked = True
        if not _agrees(w, out, whole):
            warnings.warn(
                "the faster pass and LeRobot's own give different results with this version of LeRobot: training goes on with LeRobot's own"
            )
            w.forward = w.mrob_whole
            return w.forward(**whole)
    return [None, out], None


@torch.no_grad()
def _agrees(w, out, whole):
    """the first two samples of the first batch through LeRobot's own pass: is the output of the action expert the same but for rounding?"""
    k = {a: b[:2] if torch.is_tensor(b) else b for a, b in whole.items()}
    k["inputs_embeds"] = [x[:2] for x in whole["inputs_embeds"]]
    own = w.mrob_whole(**k)[0][1].float()
    return bool((own - out[:2].float()).norm() <= TOLERANCE * own.norm())


def _trained(w, kv, s, x, attention_mask, position_ids, P):
    """the state token `s` and the action expert `x`, with gradients; `kv`: keys and values of the P frozen tokens before them"""
    B, S = s.shape[:2]
    L = P + S
    hd = w.vlm.config.text_config.head_dim
    att = lambda *a: _attend(w, *a)
    vlm, exp = w.get_model_layers([w.get_vlm_model().text_model, w.lm_expert])
    ps, px = position_ids[:, P:L], position_ids[:, L:]
    for i, (a, b) in enumerate(zip(vlm, exp)):
        K, V = kv[i]
        q, k, v = _qkv(a, s)
        last = i + 1 == len(vlm)
        if _joint(w, i):
            if b is not None:
                q2, k2, v2 = _qkv(b, x)
                q, k, v = torch.cat([q, q2], 1), torch.cat([k, k2], 1), torch.cat([v, v2], 1)
            e = L + (x.shape[1] if b is not None else 0)
            p = position_ids[:, P:e]
            q, k = _rope(q, p), _rope(k, p)
            o = att(attention_mask[:, P:e, :e], B, hd, q, torch.cat([K, k], 1), torch.cat([V, v], 1))
            so, xo = o[:, :S], o[:, S:]
        else:
            q, k = _rope(q, ps), _rope(k, ps)
            k, v = torch.cat([K, k], 1), torch.cat([V, v], 1)
            so = None if last else att(attention_mask[:, P:L, :L], B, hd, q, k, v)
            if b is not None:
                y = b.self_attn
                h = b.input_layernorm(x).to(y.q_proj.weight.dtype)
                q2 = y.q_proj(h).view(*h.shape[:-1], -1, y.head_dim)
                k2 = y.k_proj(k.to(y.k_proj.weight.dtype).reshape(B, L, -1)).view(B, L, -1, y.head_dim)
                v2 = y.v_proj(v.to(y.v_proj.weight.dtype).reshape(B, L, -1)).view(B, L, -1, y.head_dim)
                xo = att(attention_mask[:, L:, :L], B, hd, _rope(q2, px - px.min(1, keepdim=True).values), k2, v2)
        if not last:
            s = _rest(a, so, s)
        if b is not None:
            x = _rest(b, xo, x)
    return w.lm_expert.norm(x)


def _smolvla(policy):
    return getattr(policy, "name", None) == "smolvla" and hasattr(getattr(policy, "model", None), "vlm_with_expert")


def frozen(policy) -> bool:
    return (
        _smolvla(policy)
        and policy.config.freeze_vision_encoder
        and policy.config.train_expert_only
        and not policy.config.compile_model
    )


def speed_up(policy):
    """Change a LeRobot SmolVLA policy with a frozen vision and language model in place; every other policy is returned as it is.
    Also makes the policy take the features of `write_features` where a batch holds them; stops when they come from other weights."""
    if not frozen(policy):
        for r in served:
            r.pictures_again()
        served.clear()
        return policy
    m = policy.model
    w = m.vlm_with_expert
    if served and w.get_vlm_model().vision_model.dtype != torch.bfloat16:
        warnings.warn(
            "this policy runs its vision model in another precision than bfloat16: the stored features are not used"
        )
        for r in served:
            r.pictures_again()
        served.clear()
    if served:
        for r in served:
            if not r.features.matches(policy):
                raise ValueError(
                    f"the stored {r.features.folder.name} come from another vision model or picture size than this policy's: run `python -m mlcodec_robotics {r.features.folder.name}` with this policy"
                )
    if hasattr(w, "mrob_whole"):
        return policy
    w.mrob_whole, w.mrob_tokens, w.mrob_checked = w.forward, 0, False
    w.mrob_stored, w.mrob_catch = None, False
    w.forward = types.MethodType(_forward, w)
    embed, images, vision, seen = m.embed_prefix, policy.prepare_images, w.embed_image, w.get_vlm_model()

    def embed_prefix(*a, **k):
        e, pad, att = embed(*a, **k)
        f = att[0].int()
        n = int(f.argmax()) if bool(f.any()) else 0  # the first token of a new attention block is the state
        w.mrob_tokens = n if n and bool(pad[:, n:].all()) else 0
        return e, pad, att

    def prepare_images(batch):
        keys = [k for k in policy.config.image_features if k in batch]
        T, d = _shape(policy)
        w.mrob_stored = None
        if keys and all(batch[k].dtype == torch.int16 for k in keys):
            return stored_keys(batch, keys, T, d)
        if not keys or any(batch[k].shape[-2:] != (T, d) or batch[k].dtype != torch.bfloat16 for k in keys):
            return images(batch)
        if torch.is_grad_enabled() and any(
            q.requires_grad for q in [*seen.vision_model.parameters(), *seen.connector.parameters()]
        ):
            raise ValueError(
                "the vision model is being trained, stored features cannot be used: train with `--plain` or delete them"
            )
        x = [batch[k].reshape(len(batch[k]), -1, T, d)[:, -1] for k in keys]
        masks = [
            batch[f"{k}_padding_mask"].bool()
            if f"{k}_padding_mask" in batch
            else torch.ones(len(x[0]), dtype=torch.bool, device=x[0].device)
            for k in keys
        ]
        empty = min(sum(k not in batch for k in policy.config.image_features), policy.config.empty_cameras)
        if empty:
            size = policy.config.resize_imgs_with_padding
            blank = (
                vision(torch.full((1, 3, size[1], size[0]), -1.0, device=x[0].device))
                .to(x[0].dtype)
                .expand(len(x[0]), -1, -1)
            )
            x += [blank] * empty
            masks += [torch.zeros_like(masks[0])] * empty
        return x, masks

    def stored_keys(batch, keys, T, d):
        """the keys and values wait in `mrob_stored`; empty pictures keep the places of the real ones"""
        if any(q.requires_grad for q in w.vlm.parameters()):
            raise ValueError(
                "a part of the frozen model is being trained, stored keys cannot be used: train with `--plain` or delete them"
            )
        x = [batch[k].flatten(1, -2)[:, -1] for k in keys]
        order = torch.stack([v[:, 0] for v in x], 1)
        own = next((r.features for r in served if r.features and r.features.folder.name == "keys"), None)
        if (
            own is None
            or not bool((order == torch.arange(len(keys), device=order.device)).all())
            or len(keys) != len(own.info["cameras"])
        ):
            raise ValueError(
                "the stored keys were made with other cameras or another order of them: run `python -m mlcodec_robotics keys` with the rename_map of this training"
            )
        data = x[0][:, 1:]
        if not own.text_is_the_same(
            data, batch["observation.language.tokens"], batch["observation.language.attention_mask"]
        ):
            raise ValueError(
                "the stored keys were made with another text of the task: run `python -m mlcodec_robotics keys` again"
            )
        w.mrob_stored = (own, data)
        B, dev = len(data), data.device
        empty = min(sum(k not in batch for k in policy.config.image_features), policy.config.empty_cameras)
        blank = torch.zeros(1, 1, 1, dtype=torch.bfloat16, device=dev).expand(B, T, d)
        seen_ = torch.ones(B, dtype=torch.bool, device=dev)
        return [blank] * (len(keys) + empty), [seen_] * len(keys) + [~seen_] * empty

    m.embed_prefix, policy.prepare_images, w.embed_image = (
        embed_prefix,
        prepare_images,
        lambda x: x if x.ndim == 3 else vision(x),
    )
    return policy


# ---------------------------------------------------------------- the features on disk
def _shape(policy):
    """tokens and numbers per token of a picture"""
    v = policy.model.vlm_with_expert.vlm.config
    w, h = policy.config.resize_imgs_with_padding
    p = v.vision_config.patch_size
    return (w // p) * (h // p) // v.scale_factor**2, v.text_config.hidden_size


def fingerprint(policy):
    """of everything that turns a picture into features: the weights of the vision model and its connector, and the picture size"""
    v = policy.model.vlm_with_expert.get_vlm_model()
    h = hashlib.sha256(json.dumps(["smolvla", list(policy.config.resize_imgs_with_padding)]).encode())
    for part in (v.vision_model, v.connector):
        _hash(h, part)
    return h.hexdigest()


def _hash(h, part):
    for name, x in sorted(part.state_dict().items()):
        h.update(name.encode())
        h.update(str(tuple(x.shape)).encode())
        h.update(
            x.detach().to(torch.bfloat16).contiguous().view(-1).view(torch.uint8).cpu().numpy().tobytes()
            if x.is_floating_point()
            else x.cpu().numpy().tobytes()
        )


class Features:
    """the stored features of a packed folder; picklable, the files are opened again on the other side"""

    def __init__(self, root):
        self.folder = Path(root) / FOLDER / NAME
        self.info = json.loads((self.folder / "features.json").read_text())
        self._maps = {}
        self.shape = (self.info["rows"], self.info["tokens"], self.info["width"])
        for f in self.info["cameras"].values():
            if (self.folder / f["file"]).stat().st_size != 2 * int(np.prod(self.shape)):
                raise ValueError(f"damaged features: {f['file']} has the wrong size")

    def __getstate__(self):
        return {**self.__dict__, "_maps": {}}

    def rows(self, camera, rows):
        """bfloat16, rows x tokens x width"""
        if camera not in self._maps:
            self._maps[camera] = np.memmap(
                self.folder / self.info["cameras"][camera]["file"], np.uint16, "r", shape=self.shape
            )
        return torch.from_numpy(self._maps[camera][np.asarray(rows, np.int64)]).view(torch.bfloat16)

    def matches(self, policy):
        return self.info["fingerprint"] == fingerprint(policy)

    def verify(self):
        for f in self.info["cameras"].values():
            if _sha(self.folder / f["file"]) != f["sha256"]:
                raise ValueError(f"damaged features: {f['file']}")
        return True


def _sha(path):
    with open(path, "rb") as f:
        return (
            hashlib.file_digest(f, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else hashlib.sha256(f.read()).hexdigest()
        )


@torch.no_grad()
def write_features(
    root: str | os.PathLike,
    policy: Any,
    batch_size: int = 32,
    device: str | None = None,
    num_workers: int = 2,
    overwrite: bool = False,
):
    """Run the frozen vision model of `policy` (a SmolVLA policy, or the name or folder of one) over every picture of a packed folder."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from . import storage  # noqa: F401  tells LeRobot about the format

    root = Path(root)
    folder = root / FOLDER / NAME
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if folder.exists() and not overwrite:
        raise FileExistsError(f"{folder} exists (overwrite=True computes it again)")
    if isinstance(policy, (str, os.PathLike)):
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        policy = SmolVLAPolicy.from_pretrained(str(policy))
    if not _smolvla(policy) or not policy.config.resize_imgs_with_padding:
        raise ValueError("features are made for SmolVLA policies with a fixed picture size only")
    global wanted
    keep, wanted = wanted, False
    try:
        data = LeRobotDataset("local/packed", root=root, return_uint8=True)
    finally:
        wanted = keep
    cams = [c for c in data.meta.camera_keys if c not in data.meta.depth_keys]
    policy = policy.to(device).eval()
    T, d = _shape(policy)
    n = len(data)
    w = policy.model.vlm_with_expert
    if not cams:
        raise ValueError("the dataset has no colour cameras")
    need = len(cams) * n * T * d * 2
    free = shutil.disk_usage(root).free
    if need > free:
        raise OSError(f"the features need {need / 1e9:.1f} GB, {free / 1e9:.1f} GB are free")
    print(f"{n} rows x {len(cams)} cameras x {T} tokens x {d}: {need / 1e9:.2f} GB", flush=True)
    tmp = folder.with_name(NAME + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    maps = {c: np.memmap(tmp / f"{i}.bf16", np.uint16, "w+", shape=(n, T, d)) for i, c in enumerate(cams)}
    at = 0
    try:
        for b in torch.utils.data.DataLoader(_Shots(data, cams), batch_size=batch_size, num_workers=num_workers):
            for c in cams:
                x = b[c].to(device)
                x = x.to(torch.float32) / 255.0 if x.dtype == torch.uint8 else x
                size = policy.config.resize_imgs_with_padding
                y = w.embed_image(_ready(x, size))
                assert tuple(y.shape[1:]) == (T, d)
                maps[c][at : at + len(y)] = y.to(torch.bfloat16).cpu().contiguous().view(torch.uint16).numpy()
            at += len(b[cams[0]])
        if at != n:
            raise ValueError("the loader gave another number of rows")
        for c in cams:
            maps.pop(c).flush()  # no name may keep a map: Windows does not rename a folder with an open file
        info = {
            "format": 1,
            "rows": n,
            "tokens": T,
            "width": d,
            "fingerprint": fingerprint(policy),
            "cameras": {c: {"file": f"{i}.bf16", "sha256": _sha(tmp / f"{i}.bf16")} for i, c in enumerate(cams)},
        }
        (tmp / "features.json").write_text(json.dumps(info, indent=1))
        if folder.exists():
            shutil.rmtree(folder)
        os.replace(tmp, folder)
    finally:
        maps.clear()
        shutil.rmtree(tmp, ignore_errors=True)
    return info


def _ready(x, size):
    """as SmolVLAPolicy.prepare_images"""
    from lerobot.policies.smolvla import modeling_smolvla as M

    return M.resize_with_pad(x, size[1], size[0], pad_value=0) * 2.0 - 1.0


class _Shots(torch.utils.data.Dataset):
    def __init__(self, data, cams):
        self.data, self.cams = data, cams

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        x = self.data[i]
        return {c: x[c] for c in self.cams}


def train(argv: list[str]) -> None:
    """LeRobot's training script with both savings; `--plain` as the first word leaves them out"""
    global wanted
    import sys
    import lerobot.scripts.lerobot_train as script

    plain = argv[:1] == ["--plain"]
    argv = argv[plain:]
    wanted = not plain
    if not plain:
        make = script.make_policy
        script.make_policy = lambda *a, **k: speed_up(make(*a, **k))
    sys.argv = ["lerobot-train", *argv]
    script.main()


def serve(reader, image_transforms):
    """called by PackedReader: the stored keys or features, when this is a training run that can use them"""
    from .keys import Keys

    kind = next((k for k in kinds if (reader.root / FOLDER / k / f"{k}.json").exists()), None)
    if not wanted or kind is None:
        return None
    if image_transforms is not None:
        warnings.warn(f"random changes of the pictures are on: the stored {kind} are not used")
        return None
    f = Keys(reader.root) if kind == "keys" else Features(reader.root)
    if f.info["rows"] != reader._numbers.reader.rows:
        raise ValueError(f"the stored {kind} have another number of rows than the dataset")
    served.append(reader)
    return f
