"""Stretches of a channel that come back exactly, in another episode or later in the same one, are kept once.

A simulator that starts from the same state computes the same numbers: an object that nobody has touched yet falls and comes to rest along
one path in every episode. The coder predicts each value from its neighbours and would pay for the same path again and again. Here the
path goes into a store that belongs to the shared model, and a block names the pieces it takes from there (first row, length, place in
the store). Before a block is coded, the rows of a piece are replaced by the value before it, which costs almost nothing; after
decoding they are copied from the store. Sensors of real robots never repeat a long stretch in full precision, so nothing changes there.

Copyright (c) 2026 Sofia Budman.
"""

import struct
import zlib

import numpy as np

from . import codec
from ._mlcodec import ints

LEAST = 6  # rows of a piece


def _candidate(o, edges):
    """is a stretch of three rows, not all equal, often seen in full precision before? Cheap test for the many channels where it is not"""
    if len(o) < 64:
        return False
    u = o.astype(np.uint64)
    with np.errstate(over="ignore"):
        h = (u[:-2] * np.uint64(0x9E3779B97F4A7C15) ^ u[1:-1]) * np.uint64(0xC2B2AE3D27D4EB4F) ^ u[2:]
    move = (u[2:] != u[1:-1]) & (u[1:-1] != u[:-2])
    inside = np.ones(len(o), bool)
    inside[edges[1:-1]] = False
    inside[np.minimum(edges[1:-1] + 1, len(o) - 1)] = False
    h = h[move & inside[2:]] if len(edges) > 2 else h[move]
    return len(h) - len(np.unique(h)) > 0.02 * len(o)


def _bits(o):
    """entropy of the movement in bits: a low estimate of what the coder pays for a value"""
    _, n = np.unique(np.diff(o), return_counts=True)
    p = n / n.sum()
    return float(-(p * np.log2(p)).sum())


def _plan(o, edges):
    """(values of the store, pieces of every block as (row, length, place))"""
    v = o.tolist()
    first: dict = {}  # value -> the first row that held it, in earlier blocks only
    end = np.repeat(edges[1:], np.diff(edges)).tolist()
    pieces = []
    for lo, hi in zip(edges[:-1].tolist(), edges[1:].tolist()):
        mine, i = [], lo
        while i < hi:
            p, n = first.get(v[i]), 0
            if p is not None:
                stop = min(hi - i, end[p] - p)
                while n < stop and v[p + n] == v[i + n]:
                    n += 1
            if n >= LEAST and len(set(v[i : i + n])) > n // 2:
                mine.append((i - lo, n, p))
                i += n
            else:
                i += 1
        for t in range(lo, hi):
            first.setdefault(v[t], t)
        pieces.append(mine)
    use = np.zeros(len(v), bool)
    for mine in pieces:
        for _, n, p in mine:
            use[p : p + n] = True
    place = np.cumsum(use) - 1
    out = []
    for b, mine in enumerate(pieces):
        lo, hi = int(edges[b]), int(edges[b + 1])
        got = [(i, n, int(place[p])) for i, n, p in mine]
        free = use[
            lo:hi
        ].copy()  # what others copy from here is in the store, so this block takes it from there as well
        for i, n, _ in mine:
            free[i : i + n] = False
        runs = np.flatnonzero(np.diff(np.r_[False, free, False].astype(np.int8))).reshape(-1, 2).tolist()
        got += [(a, z - a, int(place[lo + a])) for a, z in runs if z - a > 1]
        out.append(sorted(got))
    return o[use], out


def _pack(a):
    """an int32 or int64 array: count, kind, length, bytes"""
    raw = a.tobytes()
    best = min(((0, zlib.compress(raw, 9)), (1, ints.encode(a) if a.size else b"")), key=lambda q: len(q[1]) or 1 << 60)
    return struct.pack("<IBI", a.size, *(best[0], len(best[1]))) + best[1]


def _unpack(b, at, dt, most):
    n, kind, size = struct.unpack_from("<IBI", b, at)
    at += 9
    part = b[at : at + size]
    if n > most or len(part) != size or kind > 1:
        raise ValueError("damaged file: bad repeats")
    if kind:
        a = np.asarray(ints.decode(part, dt, (n,)))
    else:
        d = zlib.decompressobj()
        raw = d.decompress(part, n * np.dtype(dt).itemsize + 1)
        if len(raw) != n * np.dtype(dt).itemsize:
            raise ValueError("damaged file: bad repeats")
        a = np.frombuffer(raw, dt)
    return a, at + size


class Repeats:
    """`where[channel]` = (store, list of pieces for every block)"""

    def __init__(self, where):
        self.where = where

    def fill(self, channels, edges):
        """the channels as the coder gets them"""
        out = list(channels)
        for c, (_, blocks) in self.where.items():
            x = out[c] = channels[c].copy()
            rest = x[0]
            for b, mine in enumerate(blocks):
                s = x[edges[b] : edges[b + 1]]
                for i, n, _ in mine:
                    s[i : i + n] = s[i - 1] if i else s[n] if n < len(s) else rest
        return out

    def restore(self, block, channel, x):
        """put the pieces of a block back into its decoded values"""
        q = self.where.get(channel)
        if q is not None:
            for i, n, p in q[1][block]:
                x[i : i + n] = q[0][p : p + n]

    def tobytes(self):
        ch = sorted(self.where)
        i32 = lambda q: np.array(list(q), np.int32)
        flat = [m for c in ch for mine in self.where[c][1] for m in mine]
        store = [codec._ord(np.ascontiguousarray(self.where[c][0])) for c in ch]
        parts = [
            i32(ch),
            i32(len(s) for s in store),
            i32(len(mine) for c in ch for mine in self.where[c][1]),
            *(i32(m[k] for m in flat) for k in range(3)),
            np.concatenate([np.diff(s, prepend=np.int64(0)) for s in store]).astype(np.int64),
        ]
        return b"".join(_pack(a) for a in parts)

    @classmethod
    def frombytes(cls, b, types, block_rows):
        rows, most, at, parts = sum(block_rows), 0, 0, []
        most = min(rows * len(types), 1 << 31)
        for dt in [np.int32] * 6 + [np.int64]:
            a, at = _unpack(b, at, dt, most)
            parts.append(a)
        ch, size, count, row, length, place, store = parts
        nb = len(block_rows)
        T = np.asarray(block_rows, np.int64)
        good = (
            at == len(b)
            and len(np.unique(ch)) == len(ch) == len(size)
            and len(count) == nb * len(ch)
            and (not len(ch) or (ch.min() >= 0 and ch.max() < len(types) and size.min() > 0 and count.min() >= 0))
            and all(np.dtype(types[c]).kind == "f" for c in ch)
            and int(size.astype(np.int64).sum()) == len(store)
            and int(count.astype(np.int64).sum()) == len(row) == len(length) == len(place)
        )
        if good and len(row):
            r, n, p = (q.astype(np.int64) for q in (row, length, place))
            good = (
                min(r.min(), p.min()) >= 0
                and n.min() > 0
                and bool((r + n <= np.repeat(np.tile(T, len(ch)), count)).all())
                and bool((p + n <= np.repeat(np.repeat(size.astype(np.int64), nb), count)).all())
            )
        if not good:
            raise ValueError("damaged file: bad repeats")
        pieces = list(zip(row.tolist(), length.tolist(), place.tolist()))
        cut = np.r_[0, np.cumsum(count, dtype=np.int64)].tolist()
        s = np.r_[0, np.cumsum(size, dtype=np.int64)].tolist()
        where = {}
        for k, c in enumerate(ch.tolist()):
            with np.errstate(over="ignore"):
                values = codec._unord(np.cumsum(store[s[k] : s[k + 1]]), np.dtype(types[c]))
            where[c] = (values, [pieces[cut[k * nb + i] : cut[k * nb + i + 1]] for i in range(nb)])
        return cls(where)


def find(channels, edges):
    """Repeats for the channels where they look worth it, or None. Whether the file really gets smaller is for the caller to try."""
    edges = np.asarray(edges, np.int64)
    where = {}
    for c, x in enumerate(channels):
        if x.dtype.kind != "f":
            continue
        o = codec._ord(np.ascontiguousarray(x))
        if not _candidate(o, edges):
            continue
        store, blocks = _plan(o, edges)
        named = sum(m[1] for mine in blocks for m in mine)
        if named * _bits(o) / 8 > 1000 + x.itemsize * len(store) + 6 * sum(map(len, blocks)):
            where[c] = (codec._unord(store, x.dtype), blocks)
    return Repeats(where) if where else None
