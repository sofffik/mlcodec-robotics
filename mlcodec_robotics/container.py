"""The `.mrob` file: the numeric columns of many episodes, one shared model, blocks that decode on their own.

    write(path, {"state": state_2d, "reward": reward_1d}, episode_ids)
    with Reader(path) as r:
        r.window(r.episodes[0], 10, 32)      # dict name -> array, values bit-identical

Layout, little-endian:
    8 bytes  magic MROBOT03, or MROBOT04 when the file has repeats channels in a changed unit or columns coded in another order
    u64      header length
    u64      index length
    u32      CRC-32 of header + index
    header   zlib JSON: columns, episode ids and lengths, rows, model length and CRC-32, repeats length and CRC-32, meta
    model    codec.Model.tobytes()
    repeats  repeats.Repeats.tobytes(), only where the header gives their length
    index    zlib of three u32 arrays: rows per block, bytes per block, CRC-32 of each block's decoded channels
    blocks

A block's CRC covers all its channels as the coder got them (repeats have a CRC of their own), so it can be checked only when all channels are decoded.
Copyright (c) 2026 Sofia Budman.
"""

import json
import os
import struct
import threading
import zlib

import numpy as np

from . import codec, orders, repeats, units

MAGIC = b"MROBOT03"
MAGIC_NEW = b"MROBOT04"
_FIXED = struct.Struct("<8sQQI")
_CODED = {
    "float32": "float32",
    "float64": "float64",
    "int64": "int64",
    "uint64": "int64",
    "bool": "int64",
    "int8": "int64",
    "int16": "int64",
    "int32": "int64",
    "uint8": "int64",
    "uint16": "int64",
    "uint32": "int64",
}
_MAX_BLOCK_ROWS = 1 << 20
_MAX_CHANNELS = 1 << 16
_MAX_HEADER = 1 << 28


def _crc(channels):
    c = 0
    for x in channels:
        c = zlib.crc32(np.ascontiguousarray(x), c)
    return c


def _as_coded(a):
    """one column as a 2-D array of a type the coder takes"""
    if a.dtype.name == "uint64":
        return a.astype(np.uint64, copy=False).view(np.int64)
    return a.astype(_CODED[a.dtype.name], copy=False)


def _set_aside(channels, edges, wide):
    """readings that keep a channel from being coded as float32 times a unit. ({channel: (their values, their pieces in every block)}, the channels without them)"""
    where, clean = {}, list(channels)
    for c, x in enumerate(channels):
        bad = units.exceptions(x) if x.dtype == np.float64 and not wide[c] else None
        if bad is None:
            continue
        block = np.searchsorted(edges, bad, side="right") - 1
        first = np.flatnonzero(np.r_[True, (np.diff(bad) > 1) | (np.diff(block) > 0)])  # neighbours are one piece
        pieces: list[list[tuple[int, int, int]]] = [[] for _ in edges[:-1]]
        for p, n in zip(first.tolist(), np.diff(np.r_[first, len(bad)]).tolist()):
            pieces[block[p]].append((int(bad[p] - edges[block[p]]), n, p))
        # a reading of the same block takes the place, the one before if there is one: it costs almost nothing and fits the unit
        row = np.arange(len(x))
        good = np.ones(len(x), bool)
        good[bad] = False
        before = np.maximum.accumulate(np.where(good, row, -1))[bad]
        after = np.minimum.accumulate(np.where(good, row, len(x))[::-1])[::-1][bad]
        y = x.copy()
        y[bad] = x[np.where((before >= edges[block]) | (after == len(x)), before, after)]
        if units.find(y) is not None:
            where[c], clean[c] = (x[bad], pieces), y
    return where, clean


def _code(columns, edges):
    """`columns`: list of lists of channels. (order of the columns in the file, model, repeats, blocks, CRC of each block, needs the new magic)"""

    def one(xs):
        try:
            model = codec.train(xs, edges)
        except IndexError:  # codec.train fails on its cross-channel search when no sampled block has two rows
            model = codec.train(xs, edges, cross=False)
        cut = [[c[lo:hi] for c in xs] for lo, hi in zip(edges[:-1], edges[1:])]
        head, blocks = model.tobytes(), [model.encode(b) for b in cut]
        return len(head) + sum(map(len, blocks)), head, blocks, cut, [c.wide for c in model.ch]

    edges = np.asarray(edges, np.int64)
    order = list(range(len(columns)))
    flat = lambda o: [x for i in o for x in columns[i]]
    best = one(flat(order))
    other = orders.find(columns, edges)
    if other:
        r = one(flat(other))
        if r[0] < best[0]:
            best, order = r, other
    extra, channels = b"", flat(order)
    aside, clean = _set_aside(channels, edges, best[4])
    found = repeats.find(channels, edges)
    # both go into the same table of the file, and each only where it saves 1 % or more
    if 4 * sum(len(np.unique(clean[c])) for c in aside) < 0.01 * best[0]:
        aside = {}  # float32 instead of float64 saves four bytes for each different value at most, so do not even try
    if aside:
        more = repeats.Repeats(aside).tobytes()
        r = one(clean)
        if r[0] + len(more) < 0.99 * best[0]:
            best, extra, channels = r, more, clean
        else:
            aside = {}
    if found:
        found.where = {c: q for c, q in found.where.items() if c not in aside}
    if found and found.where:
        more = repeats.Repeats(aside | found.where).tobytes()
        r = one(found.fill(channels, edges))
        if r[0] + len(more) < 0.99 * (best[0] + len(extra)):
            best, extra = r, more
    _, head, blocks, cut, wide = best
    unit = any(w not in (0, 1) for w in wide)
    return order, head, extra, blocks, [_crc(b) for b in cut], unit or bool(extra) or order != sorted(order)


def write(
    path: str | os.PathLike,
    columns: dict[str, np.ndarray],
    episode_ids: np.ndarray,
    max_block_rows: int = 4096,
    meta: dict | None = None,
) -> None:
    """Write `columns` (ordered name -> 1-D or 2-D array, one row count) to `path`.

    `episode_ids` has one integer per row; the rows of an episode must be next to each other.
    """
    max_block_rows = int(max_block_rows)
    if not 1 <= max_block_rows <= _MAX_BLOCK_ROWS:
        raise ValueError(f"max_block_rows must be 1..{_MAX_BLOCK_ROWS}")
    ids = np.asarray(episode_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("episode_ids must be a 1-D integer array")
    rows = len(ids)
    if not columns:
        raise ValueError("no columns")
    specs, parts = [], []
    for name, a in columns.items():
        a = np.asarray(a)
        if a.dtype.name not in _CODED:
            raise TypeError(f"column {name!r}: dtype {a.dtype} is not supported")
        if a.ndim not in (1, 2) or len(a) != rows or (a.ndim == 2 and a.shape[1] < 1):
            raise ValueError(f"column {name!r}: expected {rows} rows of 1 or 2 dimensions, got shape {a.shape}")
        b = _as_coded(a.reshape(rows, 1) if a.ndim == 1 else a)
        specs.append({"name": str(name), "dtype": a.dtype.name, "width": int(b.shape[1]), "ndim": a.ndim})
        parts.append([np.ascontiguousarray(b[:, i]) for i in range(b.shape[1])])
    if len({s["name"] for s in specs}) != len(specs):
        raise ValueError("column names must be distinct")
    if sum(map(len, parts)) > _MAX_CHANNELS:
        raise ValueError(f"more than {_MAX_CHANNELS} scalar channels")

    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1] if rows else np.zeros(0, np.int64)
    ep_ids = [int(ids[s]) for s in starts]
    if len(set(ep_ids)) != len(ep_ids):
        raise ValueError("the rows of an episode must be contiguous")
    lengths = np.diff(np.r_[starts, rows]).astype(int).tolist()
    edges = [0]
    for s, n in zip(starts.tolist(), lengths):
        edges += [min(s + k, s + n) for k in range(max_block_rows, n + max_block_rows, max_block_rows)]

    plain = list(range(len(parts)))
    order, model_bytes, again, blocks, crcs, new = _code(parts, edges) if rows else (plain, b"", b"", [], [], False)

    about = {
        "columns": specs,
        "episodes": ep_ids,
        "lengths": lengths,
        "rows": rows,
        "blocks": len(blocks),
        "max_block_rows": max_block_rows,
        "model_len": len(model_bytes),
        "model_crc": zlib.crc32(model_bytes),
        "meta": {} if meta is None else meta,
    }
    if order != plain:
        about["order"] = order
    if again:
        about |= {"repeats_len": len(again), "repeats_crc": zlib.crc32(again)}
    head = zlib.compress(json.dumps(about, separators=(",", ":")).encode(), 9)
    index = np.concatenate([np.diff(edges), [len(b) for b in blocks], crcs]).astype("<u4").tobytes()
    index = zlib.compress(index, 9)
    tmp = os.fspath(path) + ".tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(
                _FIXED.pack(MAGIC_NEW if new else MAGIC, len(head), len(index), zlib.crc32(index, zlib.crc32(head)))
            )
            f.write(head)
            f.write(model_bytes)
            f.write(again)
            f.write(index)
            for b in blocks:
                f.write(b)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _inflate(data, limit, what):
    d = zlib.decompressobj()
    out = d.decompress(data, limit + 1)
    if len(out) > limit or not d.eof or d.unused_data:
        raise ValueError(f"damaged file: bad {what}")
    return out


def _count(v, lo, hi, what):
    if type(v) is not int or not lo <= v <= hi:
        raise ValueError(f"damaged file: bad {what}")
    return v


class Reader:
    """Read a `.mrob` file. Safe to use from threads; picklable (the file is opened again on the other side).

    `check` is the default for the CRC check of blocks whose channels are all decoded.
    """

    def __init__(self, path, check=True):
        self.path = os.path.abspath(os.fspath(path))
        self.check = bool(check)
        self._lock = threading.Lock()
        self._pid = os.getpid()
        self._f = open(self.path, "rb", buffering=0)
        try:
            self._parse()
        except ValueError:
            self.close()
            raise
        except OSError:
            self.close()
            raise
        except Exception as e:  # any other failure while parsing means the content is not what was written
            self.close()
            raise ValueError(f"damaged file {self.path}: {type(e).__name__}: {e}") from e

    def _parse(self):
        size = os.fstat(self._f.fileno()).st_size
        if size < _FIXED.size:
            raise ValueError(f"not a .mrob file (too short): {self.path}")
        magic, nh, ni, crc = _FIXED.unpack(self._read(0, _FIXED.size))
        if magic not in (MAGIC, MAGIC_NEW):
            raise ValueError(f"not a .mrob file (wrong magic): {self.path}")
        if nh + ni > size - _FIXED.size:
            raise ValueError("damaged or truncated file: header does not fit")
        head = self._read(_FIXED.size, nh)
        # the index lies after the model and the repeats, whose lengths are in the header
        h = json.loads(_inflate(head, min(_MAX_HEADER, 1100 * nh + 1024), "header"))
        nm = _count(h["model_len"], 0, size - _FIXED.size - nh - ni, "model length")
        nr = 0
        if magic == MAGIC_NEW:
            nr = _count(h.get("repeats_len", 0), 0, size - _FIXED.size - nh - ni - nm, "repeats length")
        index = self._read(_FIXED.size + nh + nm + nr, ni)
        if zlib.crc32(index, zlib.crc32(head)) != crc:
            raise ValueError("damaged or truncated file: header checksum does not match")

        rows = _count(h["rows"], 0, 1 << 48, "row count")
        nb = _count(h["blocks"], 0, size // 4, "block count")
        mbr = _count(h["max_block_rows"], 1, _MAX_BLOCK_ROWS, "max_block_rows")
        self.schema, at = {}, 0
        self._first = {}
        for s in h["columns"]:
            name, dt = s["name"], s["dtype"]
            width = _count(s["width"], 1, _MAX_CHANNELS, "column width")
            ndim = _count(s["ndim"], 1, 2, "column ndim")
            if not isinstance(name, str) or name in self.schema or dt not in _CODED or (ndim == 1 and width != 1):
                raise ValueError("damaged file: bad column")
            self.schema[name] = (np.dtype(dt), width, ndim)
        names = list(self.schema)
        order = h.get("order", list(range(len(names)))) if magic == MAGIC_NEW else list(range(len(names)))
        if any(type(i) is not int for i in order) or sorted(order) != list(range(len(names))):
            raise ValueError("damaged file: bad order of columns")
        stored = [names[i] for i in order]
        for name in stored:
            self._first[name] = at
            at += self.schema[name][1]
        self._channels = _count(at, 1, _MAX_CHANNELS, "channel count")
        self._coded = [np.dtype(_CODED[self.schema[n][0].name]) for n in stored for _ in range(self.schema[n][1])]

        ix = _inflate(index, 12 * nb, "index")
        if len(ix) != 12 * nb:
            raise ValueError("damaged file: index length")
        br, bl, bc = np.frombuffer(ix, "<u4").reshape(3, nb).astype(np.int64)
        if nb and (br.min() < 1 or br.max() > mbr or bl.min() < 4 or bl.max() > 64 + 11 * self._channels * mbr):
            raise ValueError("damaged file: bad block index")
        base = _FIXED.size + nh + nm + nr + ni
        if base + int(bl.sum()) != size or int(br.sum()) != rows:
            raise ValueError("damaged or truncated file: size does not match the index")
        self._brows, self._blen, self._bcrc = br.tolist(), bl.tolist(), bc.tolist()
        self._boff = (base + np.r_[0, np.cumsum(bl)][:-1]).astype(np.int64).tolist()

        ids, lengths = h["episodes"], h["lengths"]
        if len(ids) != len(lengths) or any(type(i) is not int for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("damaged file: bad episode list")
        self._ep, b = {}, 0
        for ep, n in zip(ids, lengths):
            _count(n, 1, rows, "episode length")
            first, got, starts = b, 0, []
            while got < n and b < nb:
                starts.append(got)
                got += self._brows[b]
                b += 1
            if got != n:
                raise ValueError("damaged file: blocks do not match episodes")
            self._ep[ep] = (n, first, starts)
        if b != nb or sum(lengths) != rows:
            raise ValueError("damaged file: blocks do not match episodes")
        self.episodes = list(ids)
        self.rows = rows
        self.meta = h["meta"]
        self.max_block_rows = mbr

        self._model = None
        self._again = None
        if rows:
            raw = self._read(_FIXED.size + nh, nm)
            if zlib.crc32(raw) != h["model_crc"]:
                raise ValueError("damaged file: model checksum does not match")
            self._model = codec.Model.frombytes(raw)
            if [np.dtype(np.float64) if c.wide else c.dtype for c in self._model.ch] != self._coded:
                raise ValueError("damaged file: model does not match the columns")
            if nr:
                raw = self._read(_FIXED.size + nh + nm, nr)
                if zlib.crc32(raw) != h["repeats_crc"]:
                    raise ValueError("damaged file: checksum of the repeats does not match")
                self._again = repeats.Repeats.frombytes(raw, self._coded, self._brows)

    # ------------------------------------------------------------ file access
    def _read(self, off, n):
        if self._pid != os.getpid():  # forked: the parent's file position and lock must not be shared
            self._pid, self._lock = os.getpid(), threading.Lock()
            if self._f is not None:
                self._f = open(self.path, "rb", buffering=0)
        with self._lock:
            if self._f is None:
                raise ValueError("the reader is closed")
            self._f.seek(off)
            parts, left = [], n
            while left:
                p = self._f.read(left)
                if not p:
                    raise ValueError("damaged or truncated file: unexpected end")
                parts.append(p)
                left -= len(p)
        return parts[0] if len(parts) == 1 else b"".join(parts)

    def close(self):
        with self._lock:
            if self._f is not None:
                self._f.close()
                self._f = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __getstate__(self):
        return {"path": self.path, "check": self.check}

    def __setstate__(self, state):
        self.__init__(state["path"], state["check"])

    # ------------------------------------------------------------ data
    @property
    def columns(self) -> list[str]:
        return list(self.schema)

    def length(self, ep: int) -> int:
        return self._ep[ep][0]

    def episode(self, ep: int, columns: list[str] | None = None, check: bool | None = None) -> dict[str, np.ndarray]:
        """all rows of an episode: dict name -> array"""
        return self.window(ep, 0, self.length(ep), columns, check)

    def window(
        self, ep: int, start: int, length: int, columns: list[str] | None = None, check: bool | None = None
    ) -> dict[str, np.ndarray]:
        """rows start .. start + length - 1 of an episode; IndexError when that leaves the episode.
        With `columns` that leave out the last stored column the checksums are not verified."""
        n, first, starts = self._ep[ep]
        if start < 0 or length < 0 or start + length > n:
            raise IndexError(f"rows {start}..{start + length} are outside episode {ep} of {n} rows")
        columns = list(self.schema) if columns is None else list(columns)
        for c in columns:
            if c not in self.schema:
                raise KeyError(c)
        check = self.check if check is None else check
        hit = (
            [k for k, s in enumerate(starts) if s < start + length and s + self._brows[first + k] > start]
            if length
            else []
        )
        lo = starts[hit[0]] if hit else start
        total = starts[hit[-1]] + self._brows[first + hit[-1]] - lo if hit else 0

        # one buffer per column over the whole blocks, then cut to the window
        last = max((self._first[c] + self.schema[c][1] - 1 for c in columns), default=-1)
        full = check and last == self._channels - 1
        wanted = list(self.schema) if full else columns
        buf = {c: np.empty((total, self.schema[c][1]), _CODED[self.schema[c][0].name]) for c in wanted}
        chan = [None] * (last + 1)
        for c, a in buf.items():
            for i in range(a.shape[1]):
                chan[self._first[c] + i] = a[:, i]
        if hit and last >= 0:
            need = max(self._brows[first + k] for k in hit)
            scratch = {}
            at = 0
            for k in hit:
                b = first + k
                T = self._brows[b]
                out = []
                for i, x in enumerate(chan):
                    if x is None:  # decoded only because a later channel depends on it
                        dt = self._coded[i]
                        if dt not in scratch:
                            scratch[dt] = np.empty(need, dt)
                        out.append(scratch[dt][:T])
                    else:
                        out.append(x[at : at + T])
                self._model.decode(self._read(self._boff[b], self._blen[b]), T, last=last, out=out)
                if full and _crc(out) != self._bcrc[b]:
                    raise ValueError(f"damaged block {b} (episode {ep}): checksum does not match")
                if self._again:
                    for i in self._again.where:
                        if i <= last and chan[i] is not None:
                            self._again.restore(b, i, out[i])
                at += T

        result = {}
        for c in columns:
            dtype, width, ndim = self.schema[c]
            a = buf[c][start - lo : start - lo + length]
            if ndim == 1:
                a = a[:, 0]
            if dtype.name == "uint64":
                a = a.view(np.uint64).copy()
            elif dtype != a.dtype:
                a = a.astype(dtype)
            elif len(a) != total or ndim == 1:
                a = a.copy()
            result[c] = a
        return result

    def load(
        self,
        columns: list[str] | None = None,
        episodes: list[int] | None = None,
        check: bool | None = None,
        threads: int | None = None,
        out: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        """Whole episodes at once: dict name -> one array, the rows of episode after episode (all of them unless `episodes` is given).

        Much faster than calling `episode` for each: many episodes are decoded side by side and all processor cores work.
        `out` may hold the arrays to fill (dict name -> array of the column's type and shape). Values are those of `episode`.
        With `columns` that leave out the last stored column the checksums are not verified.
        """
        columns = list(self.schema) if columns is None else list(columns)
        eps = self.episodes if episodes is None else list(episodes)
        for c in columns:
            if c not in self.schema:
                raise KeyError(c)
        blocks = [first + k for n, first, starts in (self._ep[e] for e in eps) for k in range(len(starts))]
        T = np.array([self._brows[b] for b in blocks], np.int64)
        row = np.r_[0, np.cumsum(T)][:-1]
        rows = int(T.sum())
        result = {}
        for c in columns:
            dtype, width, ndim = self.schema[c]
            shape = (rows,) if ndim == 1 else (rows, width)
            result[c] = np.empty(shape, dtype) if out is None else out[c]
            if result[c].dtype != dtype or result[c].shape != shape:
                raise ValueError(f"out[{c!r}] must be {dtype} of shape {shape}")
        last = max((self._first[c] + self.schema[c][1] - 1 for c in columns), default=-1)
        if not rows or last < 0:
            return result
        chan = [None] * (last + 1)
        for c, a in result.items():
            a = a.reshape(rows, 1) if a.ndim == 1 else a
            for i in range(a.shape[1]):
                chan[self._first[c] + i] = a[:, i]
        check = (self.check if check is None else check) and last == self._channels - 1
        # parts of about 64 MB of the file, so that a large one is not in memory twice; blocks that lie together are read together
        i = 0
        while i < len(blocks):
            j, size = i, 0
            while j < len(blocks) and (j == i or size + self._blen[blocks[j]] <= 1 << 26):
                size += self._blen[blocks[j]]
                j += 1
            data, at, k = [], [], i
            total = 0
            while k < j:
                e, n = k, 0
                while e < j and self._boff[blocks[e]] == self._boff[blocks[k]] + n:
                    at.append(total + n)
                    n += self._blen[blocks[e]]
                    e += 1
                data.append(self._read(self._boff[blocks[k]], n))
                total += n
                k = e
            ok, crc = self._model.decode_many(
                data[0] if len(data) == 1 else b"".join(data),
                at,
                [self._blen[b] for b in blocks[i:j]],
                T[i:j],
                row[i:j],
                chan,
                crc=check,
                threads=threads,
            )
            if check:
                ok &= crc == np.array([self._bcrc[b] for b in blocks[i:j]], np.uint32)
            if not ok.all():
                raise ValueError(
                    f"damaged block {blocks[i + int(np.argmin(ok))]}: it does not decode or its checksum does not match"
                )
            if self._again:
                for c in self._again.where:
                    if c <= last and chan[c] is not None:
                        for k in range(i, j):
                            self._again.restore(blocks[k], c, chan[c][row[k] : row[k] + T[k]])
            i = j
        return result

    def verify(self) -> bool:
        """decode everything and check every block's CRC; ValueError on the first failure"""
        self.load(check=True)
        return True
