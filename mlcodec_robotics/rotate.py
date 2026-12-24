"""Many numbers that repeat each other, kept in few bits, for tables of rows x places x numbers.

The numbers of a place are turned to their principal axes. Every axis of every place gets its own whole number of bits, most of them none: always one more
where it takes away most of the error. A row always has the same size, so any row can be read alone, and a graphics card undoes it with shifts and one matrix
product. Rotation and bits for every axis are known from transform coding and, for the keys and values of language models, from KVTC (arXiv 2511.01815),
which codes the result with DEFLATE; here nothing follows the rounding.

Copyright (c) 2026 Sofia Budman.
"""

import torch

MOST = 8  # bits for one number


def _levels(u):
    """error and step of the best uniform rounding to 2^b values, b = 0 to 8, for numbers of variance 1 like `u`"""
    error, step = [1.0], [1.0]
    for b in range(1, MOST + 1):
        half = 2.0 ** (b - 1)
        tried = []
        for s in torch.logspace(-2.0, 0.4, 61).tolist():
            q = ((u / s).floor().clamp(-half, half - 1) + 0.5) * s
            tried.append(((q - u).square().mean().item(), s))
        e, s = min(tried)
        error.append(min(e, error[-1]))
        step.append(s)
    return error, step


def _spend(var, error, total):
    """bits for every axis and place: `total` of them where they help most"""
    gain = [max((error[b] - error[c]) / (c - b) for c in range(b + 1, MOST + 1)) for b in range(MOST)]
    gain = torch.tensor(gain, dtype=torch.float64, device=var.device).cummin(0)[0].clamp(min=1e-30).log2()
    # one more bit is worth variance x gain: find the worth from which on bits are given
    worth = var.double().clamp(min=1e-30).log2()
    low, high = -200.0, 200.0
    count = lambda at: torch.searchsorted(-gain, (worth - at).contiguous(), right=False)
    for _ in range(60):
        at = (low + high) / 2
        low, high = (at, high) if int(count(at).sum()) > total else (low, at)
    return count(high).to(torch.uint8)


def fit(x, seen, bits, device=None, rows=16):
    """x: rows x places x numbers with their means taken off, seen: rows x places. `bits` for every number on average -> the tables. x may wait in slow memory"""
    device = device or x.device
    C = x.shape[2]
    parts = [slice(i, i + rows) for i in range(0, len(x), rows)]
    there = seen.sum(0).to(device).clamp(min=1)
    square = sum((x[i].to(device).float() * seen[i].to(device)[..., None]).square().sum((0, 1)) for i in parts)
    scale = (square / max(int(seen.sum()), 1)).sqrt().clamp(min=1e-9)
    known = lambda i: x[i].to(device).float()[seen[i].to(device)] / scale
    if int(seen.sum()) < C:
        k = torch.cat([known(i) for i in parts])
        value, side = torch.linalg.eigh(k @ k.T)
        keep = value > value[-1] * 1e-6
        axes = k.T @ (side[:, keep] / value[keep].sqrt())
    else:
        axes = torch.zeros(C, C, device=device)
        for i in parts:
            k = known(i)
            axes += k.T @ k
        axes = torch.linalg.eigh(axes)[1]
    axes = axes.flip(1)
    var = torch.zeros(x.shape[1], axes.shape[1], device=device)
    some = torch.arange(0, axes.shape[1], max(axes.shape[1] // 64, 1), device=device)
    u = []
    for i in parts:
        z = (x[i].to(device).float() / scale) @ axes * seen[i].to(device)[..., None]
        var += z.square().sum(0)
        u.append(z[..., some])
    var /= there[:, None]
    u = (torch.cat(u) / var[:, some].sqrt().clamp(min=1e-9))[seen.to(device)].ravel()
    error, step = _levels(u[:: max(len(u) // 200_000, 1)])
    n = _spend(var, error, bits * x.shape[1] * C)
    keep = (n > 0).any(0)
    if not bool(keep.any()):
        keep[0] = True
    size = torch.tensor(step, device=device)[n.long()] * var.sqrt()
    return {"scale": scale, "axes": axes[:, keep].half(), "bits": n[:, keep], "step": size[:, keep].float()}


class Rotated:
    """the tables of `fit`, ready to code (`pack`) and decode (`unpack`) on one device"""

    def __init__(self, tables, fast=False):
        self.places, self.width = tables["bits"].shape
        n = tables["bits"].flatten()
        kind = torch.float16 if fast else torch.float32
        self.groups = [(b, (n == b).nonzero()[:, 0]) for b in range(MOST, 0, -1)]
        self.groups = [(b, i) for b, i in self.groups if len(i)]
        self.at = torch.cat([i for _, i in self.groups]) if self.groups else n.nonzero()[:, 0]
        step, half = tables["step"].flatten()[self.at], 2.0 ** (n[self.at].float() - 1)
        self.step, self.first = step, (0.5 - half) * step
        self.half, self.scale, self.axes = half, tables["scale"], tables["axes"].float()
        self.back = (self.axes * self.scale[:, None]).T.to(kind)
        self.bytes = sum(b * ((len(i) + 7) // 8) for b, i in self.groups)

    def pack(self, x):
        """rows x places x numbers, means taken off -> rows x bytes"""
        z = ((x / self.scale) @ self.axes).flatten(1)[:, self.at]
        q = ((z / self.step).floor() + self.half).maximum(torch.zeros_like(self.half)).minimum(2 * self.half - 1)
        q = q.to(torch.uint8)
        out, start = [], 0
        weight = 1 << torch.arange(8, device=x.device, dtype=torch.uint8)
        for b, i in self.groups:
            c = torch.nn.functional.pad(q[:, start : start + len(i)], (0, -len(i) % 8)).view(len(q), -1, 8)
            start += len(i)
            out += [(((c >> k) & 1) * weight).sum(2, dtype=torch.uint8) for k in range(b)]
        return torch.cat(out, 1) if out else q[:, :0]

    def unpack(self, data):
        """rows x bytes -> rows x places x numbers, without the means"""
        out, start = [], 0
        shift = torch.arange(8, device=data.device, dtype=torch.uint8)
        for b, i in self.groups:
            m = (len(i) + 7) // 8
            c = 0
            for k in range(b):
                c = c + (((data[:, start : start + m, None] >> shift) & 1) << k)
                start += m
            out.append(c.flatten(1)[:, : len(i)])
        z = torch.zeros(len(data), self.places * self.width, dtype=self.back.dtype, device=data.device)
        if out:
            z[:, self.at] = (torch.cat(out, 1) * self.step + self.first).to(z.dtype)
        return (z.view(-1, self.width) @ self.back).view(len(data), self.places, -1)
