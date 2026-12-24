"""Keys and values of SmolVLA's frozen language model, stored in a few bits.

`features` keeps what the vision model makes of a picture; the frozen language model still runs over it in every step. Its keys and values are
constant as well, for one frame and one text, but in bfloat16 they take about 2.8 MB for a frame with two cameras. Most of a frame looks as in all other
frames, so the mean of every place is taken off; and the 16 layers repeat each other, so all keys and values of a place are turned together to their
principal axes (`rotate.py`). What is left is rounded, to 2 bits for each number on average.

This is the only part of the package that is not exact. `keys` prints how far the stored numbers are from the exact ones; nothing is changed in the policy
itself, which later runs on its own exact keys and values.

    python -m mlcodec_robotics keys packed --policy lerobot/smolvla_base --rename_map='{...}'      # the names of the cameras, as in training
    python -m mlcodec_robotics train ...                                                            # finds them by itself

Copyright (c) 2026 Sofia Budman.
"""

import hashlib
import json
import os
import shutil
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import frozen
from .dataset import FOLDER
from .rotate import Rotated, fit

NAME = "keys"
CALIBRATE = 512  # rows from which the means and axes are taken
PARTS = ("pictures", "text")


class _Caught(Exception):
    """carries the keys and values out of the policy's own forward pass"""


def fingerprint(policy) -> str:
    """of everything that the keys and values depend on, except the pictures and the text"""
    w, c = policy.model.vlm_with_expert, policy.config
    about = [
        "keys 2",
        version("lerobot"),
        frozen.fingerprint(policy),
        w.attention_mode,
        w.self_attn_every_n_layers,
        c.add_image_special_tokens,
        c.empty_cameras,
        len(w.lm_expert.layers),
    ]
    h = hashlib.sha256(json.dumps(about).encode())
    frozen._hash(h, w.get_vlm_model().text_model)
    return h.hexdigest()


def _sum(tokens, mask):
    """a number for each text, to notice training with another text than the one the keys were made with"""
    t = (tokens.long() + 1) * mask.long()
    return (t * (torch.arange(t.shape[1], device=t.device) * 7919 + 104729)).sum(1) % 2147483647


class Keys:
    """the stored keys and values of a packed folder; picklable. A row travels to the policy in place of the first camera's picture, as int16"""

    def __init__(self, root):
        self.folder = Path(root) / FOLDER / NAME
        self.info = json.loads((self.folder / "keys.json").read_text())
        if self.info["format"] != 2:
            raise ValueError("the stored keys were written by another version of this package")
        self.shape = (self.info["rows"], self.info["bytes"] // 2)
        if (self.folder / "keys.bin").stat().st_size != self.info["rows"] * self.info["bytes"]:
            raise ValueError("damaged keys: keys.bin has the wrong size")
        self._map = None
        self._tables: dict = {}

    def __getstate__(self):
        return {**self.__dict__, "_map": None, "_tables": {}}

    def rows(self, camera, rows):
        rows = np.asarray(rows, np.int64)
        i = self.info["cameras"][camera]
        head = np.full((len(rows), 1), i, np.int16)
        if i:
            return torch.from_numpy(head)
        if self._map is None:
            self._map = np.memmap(self.folder / "keys.bin", np.int16, "r", shape=self.shape)
        return torch.from_numpy(np.concatenate([head, self._map[rows]], 1))

    def matches(self, policy):
        return self.info["fingerprint"] == fingerprint(policy)

    def verify(self):
        for f in ("keys.bin", "tables.npz"):
            if frozen._sha(self.folder / f) != self.info["sha256"][f]:
                raise ValueError(f"damaged keys: {f}")
        return True

    def tables(self, device):
        if device not in self._tables:
            with np.load(self.folder / "tables.npz") as z:
                self._tables[device] = _ready({k: torch.from_numpy(z[k]).to(device) for k in z.files})
        return self._tables[device]

    def text_is_the_same(self, data, tokens, mask):
        x = data[:, -4:].to(torch.int64) & 0xFFFF
        return bool((x[:, 0] + (x[:, 1] << 16) == _sum(tokens, mask)).all())

    def unpack(self, data, live):
        """rows on the device of training -> keys and values of the places `live` in every layer"""
        f, (mean, places, *parts) = self.info, self.tables(data.device)
        at = torch.searchsorted(places, live)
        if len(live) > len(places) or not bool((places[at.clamp(max=len(places) - 1)] == live).all()):
            raise ValueError(
                "this batch has places that the stored keys do not hold: run `python -m mlcodec_robotics keys` again"
            )
        x = _unpack(data.contiguous().view(torch.uint8), parts)
        if len(at) != x.shape[1]:
            x, mean = x[:, at], mean[at]
        width, out = f["heads"] * f["head_dim"], []
        for j, kind in enumerate(f["types"]):
            c = slice(j * width, (j + 1) * width)
            y = (x[..., c] + mean[:, c]).to(getattr(torch, kind))
            out.append(y.view(len(data), len(at), f["heads"], f["head_dim"]))
        return list(zip(out[::2], out[1::2]))


def _ready(z):
    """tables from a file -> means, places and the coders of the pictures and of the text"""
    fast = z["mean"].device.type == "cuda"
    parts = [Rotated({k.split(".")[1]: v for k, v in z.items() if k.startswith(p + ".")}, fast) for p in PARTS]
    return z["mean"], z["places"], *parts


def _unpack(b, parts):
    out, start = [], 0
    for p in parts:
        out.append(p.unpack(b[:, start : start + p.bytes]))
        start += p.bytes
    return torch.cat(out, 1)


def write_keys(
    root: str | os.PathLike,
    policy: Any,
    bits: float = 2,
    rename_map: dict[str, str] | None = None,
    batch_size: int = 32,
    device: str | None = None,
    num_workers: int = 2,
    overwrite: bool = False,
):
    """Run the frozen part of `policy` (a SmolVLA policy, or the name or folder of one) over every row of a packed folder. Stored features are used if there are any."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from . import storage  # noqa: F401  tells LeRobot about the format

    if not 0.25 <= bits <= 6:
        raise ValueError("0.25 to 6 bits for each number")
    root = Path(root)
    folder = root / FOLDER / NAME
    if folder.exists() and not overwrite:
        raise FileExistsError(f"{folder} exists (overwrite=True computes it again)")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(policy, (str, os.PathLike)):
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        name = str(policy)
        policy = SmolVLAPolicy.from_pretrained(name)
    else:
        name = None
    policy = policy.to(device)
    keep, frozen.wanted, frozen.kinds = (frozen.wanted, frozen.kinds), True, (frozen.NAME,)
    tmp = folder.with_name(NAME + ".tmp")
    w = policy.model.vlm_with_expert if frozen._smolvla(policy) else None
    try:
        data = LeRobotDataset("local/packed", root=root)
        frozen.speed_up(policy)
        if w is None or not frozen.frozen(policy):
            raise ValueError("keys are made for SmolVLA policies whose vision and language model are frozen")
        policy.config.device = device
        pre, _ = make_pre_post_processors(
            policy.config,
            pretrained_path=name,
            dataset_stats=data.meta.stats,
            preprocessor_overrides={"device_processor": {"device": str(device)}} if name else {},
        )
        rename = rename_map or {}
        cams = [
            c
            for c in data.meta.camera_keys
            if c not in data.meta.depth_keys and rename.get(c, c) in policy.config.image_features
        ]
        if not cams:
            raise ValueError(
                f"no camera of the dataset ({', '.join(data.meta.camera_keys)}) is one of the policy ({', '.join(policy.config.image_features)}): give rename_map as in training"
            )
        order = [k for k in policy.config.image_features if k in {rename.get(c, c) for c in cams}]
        n = len(data)

        def look(items):
            """keys and values, the places they belong to and the sum of the text"""
            b = pre(
                {
                    rename.get(k, k): v
                    for k, v in torch.utils.data.default_collate(items).items()
                    if not k.endswith("_is_pad")
                }
            )
            tokens, mask = b["observation.language.tokens"], b["observation.language.attention_mask"]
            b["action"] = torch.zeros(
                len(tokens), policy.config.chunk_size, *b["action"].shape[-1:], device=tokens.device
            )
            if not w.mrob_checked:
                with torch.enable_grad():
                    policy.forward(dict(b))
                if not hasattr(w.forward, "__func__") or w.forward.__func__ is not frozen._forward:
                    raise ValueError(
                        "this version of LeRobot runs SmolVLA in another way than this package: keys cannot be stored"
                    )
            w.mrob_catch = True
            try:
                with torch.enable_grad():
                    policy.forward(dict(b))
                raise ValueError("the policy did not take the faster pass")
            except _Caught as e:
                kv, live, total = e.args
            finally:
                w.mrob_catch = False
            x = [v.flatten(2) for a in kv for v in a]
            seen = torch.cat(
                [torch.ones(len(tokens), total - mask.shape[1], dtype=torch.bool, device=mask.device), mask.bool()], 1
            )
            return x, live, seen[:, live], total - mask.shape[1], _sum(tokens, mask)

        # means and axes, from rows of all episodes and one row of every text (of the longest ones, if there are very many)
        task = data.reader._numeric("task_index", np.arange(n)).numpy().ravel()
        name_of = {int(i): str(t) for t, i in data.meta.tasks["task_index"].items()}
        kinds_of, first = np.unique(task, return_index=True)
        first = first[np.argsort([-len(name_of.get(int(k), "")) for k in kinds_of], kind="stable")][:CALIBRATE]
        some = np.unique(np.r_[np.random.default_rng(0).permutation(n)[:CALIBRATE], first])
        got = []
        with torch.no_grad():
            for i in range(0, len(some), batch_size):
                x, live, seen, text, _ = look([data[int(k)] for k in some[i : i + batch_size]])
                kinds = [str(v.dtype).split(".")[1] for v in x]
                got.append((torch.cat(x, 2).cpu(), live.cpu(), seen.cpu()))
            heads, dim = w.num_key_value_heads, w.vlm.config.text_config.head_dim
            places = torch.unique(torch.cat([l for _, l, _ in got]))
            shots = int((places < text).sum())
            C = got[0][0].shape[2]
            full = torch.zeros(len(some), len(places), C, dtype=got[0][0].dtype)
            known = torch.zeros(len(some), len(places), dtype=torch.bool)
            i = 0
            for x, l, there in got:
                at = torch.searchsorted(places, l)
                full[i : i + len(x), at] = x
                known[i : i + len(x), at] = there
                i += len(x)
            got.clear()
            mean = torch.zeros(len(places), C)
            for p in range(len(places)):  # place by place: all rows at once would need twice the memory
                x = full[known[:, p], p].float()
                mean[p] = x.mean(0)
                full[known[:, p], p] = (x - mean[p]).to(full.dtype)
            tables = {"mean": mean, "places": places}
            for part, c in zip(PARTS, (slice(0, shots), slice(shots, None))):
                tables.update({f"{part}.{k}": v.cpu() for k, v in fit(full[:, c], known[:, c], bits, device).items()})
            del full
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            np.savez(tmp / "tables.npz", **{k: v.numpy() for k, v in tables.items()})
            mean, places, *parts = _ready({k: v.to(device) for k, v in tables.items()})
            size = sum(p.bytes for p in parts) + 8
            size += size % 2
            need, free = size * n, shutil.disk_usage(root).free
            if need + 2**28 > free:
                raise OSError(f"the keys need {need / 1e9:.1f} GB, {free / 1e9:.1f} GB are free")
            print(
                f"{n} rows x {len(places)} places x {C} numbers in {bits:g} bits on average: {need / 1e9:.2f} GB",
                flush=True,
            )
            h, done, wrong, whole = hashlib.sha256(), 0, 0.0, 0.0
            with open(tmp / "keys.bin", "wb") as out:
                for items in torch.utils.data.DataLoader(
                    data, batch_size=batch_size, num_workers=num_workers, collate_fn=list
                ):
                    x, live, seen, _, sums = look(items)
                    at = torch.searchsorted(places, live)
                    if not bool((places[at.clamp(max=len(places) - 1)] == live).all()):
                        raise ValueError("a text is longer than all texts that the tables were made from")
                    full = torch.zeros(len(items), *mean.shape, device=mean.device)
                    full[:, at] = (torch.cat([v.float() for v in x], 2) - mean[at]) * seen[..., None]
                    raw = torch.cat([p.pack(v) for p, v in zip(parts, (full[:, :shots], full[:, shots:]))], 1)
                    wrong += (_unpack(raw, parts)[:, at] - full[:, at]).mul(seen[..., None]).square().sum().item()
                    whole += full.square().sum().item()
                    tail = torch.stack([(sums >> k) & 255 for k in (0, 8, 16, 24)] + [sums * 0] * 4, 1)
                    raw = torch.nn.functional.pad(raw, (0, size - 8 - raw.shape[1]))
                    b = torch.cat([raw, tail.to(torch.uint8)], 1).cpu().numpy().tobytes()
                    assert len(b) == size * len(items)
                    out.write(b)
                    h.update(b)
                    done += len(items)
            if done != n:
                raise ValueError("the loader gave another number of rows")
        error = (wrong / max(whole, 1e-30)) ** 0.5
        print(f"rounded: off by {100 * error:.1f} % of what changes from frame to frame", flush=True)
        info = {
            "format": 2,
            "rows": n,
            "bytes": size,
            "bits": bits,
            "error": error,
            "layers": len(kinds) // 2,
            "heads": heads,
            "head_dim": dim,
            "picture_places": shots,
            "types": kinds,
            "cameras": {c: order.index(rename.get(c, c)) for c in cams},
            "fingerprint": fingerprint(policy),
            "sha256": {"keys.bin": h.hexdigest(), "tables.npz": frozen._sha(tmp / "tables.npz")},
        }
        (tmp / "keys.json").write_text(json.dumps(info, indent=1))
        if folder.exists():
            shutil.rmtree(folder)
        os.replace(tmp, folder)
    finally:
        frozen.wanted, frozen.kinds = keep
        frozen.served.clear()
        shutil.rmtree(tmp, ignore_errors=True)
    return info
