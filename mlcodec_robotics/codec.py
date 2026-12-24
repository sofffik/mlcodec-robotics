"""One model for a whole dataset, blocks that decode on their own.

    model = train(X, edges)                 X: list of 1-D channels of equal length, edges: block borders
    blob  = model.encode([c[a:b] for c in X])
    back  = model.decode(blob, b - a)       list of arrays, bit-identical

`train` looks at a sample of blocks to choose, for every channel, the table of its values or its bits, the prediction
(own past, a line, a least-absolute-error fit, a fit on earlier channels at their best delays, or a copy of one) and
the context; then it counts tokens over ALL rows for the frequency tables. Copyright (c) 2026 Sofia Budman.
"""

import ctypes
import math
import os
import struct
import threading
import numpy as np
from . import units
from ._mlcodec import ints, rules

DT = {"float32": 0, "float64": 1, "int64": 2}
DTN = {v: np.dtype(k) for k, v in DT.items()}
CONST, TABLE, BITS, GRID = 0, 1, 2, 3
MAXLAG, ESC = 32, 255
_MOVE = [0.25, 0.5, 0.75, 1.5, 3, 8, 32]
_P = ctypes.c_void_p


def _load():
    here = os.path.dirname(os.path.abspath(__file__))
    names = [n for n in sorted(os.listdir(here)) if n.startswith("_rbt") and n.endswith((".so", ".dll", ".pyd"))]
    if not names:
        raise ImportError("mlcodec_robotics: the C coder is not built (pip install . or see README)")
    L = ctypes.CDLL(os.path.join(here, names[0]))
    I = ctypes.c_int
    Z = ctypes.c_size_t
    D = ctypes.c_double
    Q = ctypes.c_int64
    L.rb_new.restype = _P
    L.rb_new.argtypes = [I]
    L.rb_free.argtypes = [_P]
    L.rb_free.restype = None
    L.rb_channel.argtypes = [_P, I, I, I, I, Q, D, D, _P, I, _P, _P, _P, Q, _P, I, I, I, I, I, D, D, D]
    L.rb_tables.argtypes = [_P, I, _P, I, _P]
    L.rb_scan.argtypes = [_P, Z, _P, _P, _P, _P, _P, _P]
    L.rb_bound.restype = Q
    L.rb_bound.argtypes = [_P, Z]
    L.rb_encode.restype = Q
    L.rb_encode.argtypes = [_P, Z, _P, _P, _P, Q]
    L.rb_many.argtypes = [_P, I, _P, _P, _P, _P, _P, _P, _P, _P, I, _P, _P, _P, I]
    L.rb_decode.argtypes = [_P, _P, Q, Z, _P, _P, I]
    L.rb_widen.argtypes = [Z, _P, D, _P, Q]
    L.rb_widen.restype = None
    L.rb_narrow.argtypes = [Z, _P, Q, D, _P]
    L.rb_selftest.argtypes = [D, D, D]
    L.rb_selftest.restype = D
    if L.rb_selftest(1 + 2.0**-30, 1 - 2.0**-30, -1.0) != 0:
        raise ImportError("mlcodec_robotics: the C coder was built with fused multiply-add; it needs -ffp-contract=off")
    return L


_L = _load()
_ptr = lambda a: a.ctypes.data


def _ord(v):
    return v if v.dtype == np.int64 else rules._ordi(v)


def _unord(o, dt):
    return o.astype(np.int64) if dt == np.int64 else np.asarray(rules._unordi(o, dt))


def _narrow(x, by=1.0):
    """float32 numbers y with y * by == x bit for bit, or None: float32 readings are often stored as float64, also after a change of unit"""
    y = np.empty(len(x), np.float32)
    return y if _L.rb_narrow(len(x), _ptr(x), x.strides[0], by, _ptr(y)) else None


def _clean(v):
    d = v.astype(np.float64)
    return np.where(np.isfinite(d), d, 0.0)


class Channel:
    __slots__ = (
        "mode",
        "dtype",
        "shift",
        "cval",
        "bias",
        "base",
        "w",
        "cross",
        "table",
        "grid",
        "uo",
        "uc",
        "carry",
        "mv",
        "omin",
        "unit",
        "map",
        "freq",
        "wide",
    )

    def __init__(s, **k):
        s.mode = CONST
        s.shift = s.cval = 0
        s.bias = s.base = 0.0
        s.w = np.zeros(3)
        s.cross = []
        s.table = s.grid = None
        s.uo = s.uc = 1
        s.carry = s.mv = s.omin = 0
        s.unit = 1.0
        s.map = s.freq = None
        s.wide = 0.0  # not 0: a float64 channel that holds float32 numbers times `wide`
        for a, b in k.items():
            setattr(s, a, b)


class Model:
    def __init__(self, channels, tables=True):
        self.ch = channels
        self.h = _L.rb_new(len(channels))
        for i, c in enumerate(channels):
            cc = np.array([j for j, _, _ in c.cross], np.int32)
            cl = np.array([l for _, l, _ in c.cross], np.int32)
            cw = np.array([w for _, _, w in c.cross], np.float64)
            w = np.asarray(c.w, np.float64)
            if (
                w.shape != (3,)
                or not len(cc) == len(cl) == len(cw)
                or (c.mode == TABLE and c.table is None)
                or (c.mode == GRID and c.grid is None)
            ):
                raise ValueError("invalid model")
            t = None if c.table is None else np.ascontiguousarray(c.table, np.int64)
            rc = _L.rb_channel(
                self.h,
                i,
                c.mode,
                DT[c.dtype.name],
                c.shift,
                int(c.cval),
                c.bias,
                c.base,
                _ptr(w),
                len(cc),
                _ptr(cc),
                _ptr(cl),
                _ptr(cw),
                0 if t is None else t.size,
                None if t is None else _ptr(t),
                c.uo,
                c.uc,
                c.carry,
                c.mv,
                c.omin,
                c.unit,
                *(c.grid[:2] if c.grid else (0.0, 0.0)),
            )
            if rc:
                raise ValueError(f"invalid model (channel {i}, code {rc})")
            if tables and c.mode != CONST:
                if c.map.shape != (256,) or c.freq.ndim != 2 or c.freq.shape[1] != 256:
                    raise ValueError("invalid model")
                rc = _L.rb_tables(self.h, i, _ptr(c.map), len(c.freq), _ptr(c.freq))
                if rc:
                    raise ValueError(f"invalid frequency table (channel {i}, code {rc})")

    def __del__(self):
        if getattr(self, "h", None) and _L is not None:  # _L is gone when Python shuts down
            _L.rb_free(self.h)
            self.h = None

    def _in(self, xs):
        if len(xs) != len(self.ch):
            raise ValueError("wrong number of channels")
        T = len(xs[0])
        keep = []
        for x, c in zip(xs, self.ch):
            dt = np.dtype(np.float64) if c.wide else c.dtype
            if x.dtype != dt or x.shape != (T,):
                raise ValueError(f"expected {dt} of {T} rows, got {x.dtype} {x.shape}")
            if c.wide:
                x = _narrow(x, c.wide)
                if x is None:
                    raise ValueError(
                        "a channel that held only float32 numbers (or such numbers in another unit) in training has another value"
                    )
            keep.append(x)
        return (
            T,
            (_P * len(xs))(*[_ptr(x) for x in keep]),
            np.array([x.strides[0] for x in keep], np.int64),
            keep,
        )  # keep: the pointers need it

    def scan(self, xs):
        T, p, st, keep = self._in(xs)
        C = len(xs)
        tok, ctx, rn = (np.empty((C, T), np.uint8) for _ in range(3))
        rv = np.empty((C, T), np.uint64)
        rc = _L.rb_scan(self.h, T, p, _ptr(st), _ptr(tok), _ptr(ctx), _ptr(rv), _ptr(rn))
        if rc:
            raise ValueError(f"scan failed ({rc})")
        return tok, ctx, rn

    def fits(self, xs):
        """can these rows be coded with this model? (constant channels must hold their constant, float32 numbers stay float32 numbers)"""
        for x, c in zip(xs, self.ch):
            if c.wide:
                x = _narrow(x, c.wide)
            if x is None or c.mode == CONST and not np.all(_ord(np.ascontiguousarray(x)) == c.cval):
                return False
        return True

    def encode(self, xs):
        T, p, st, keep = self._in(xs)
        out = np.empty(_L.rb_bound(self.h, T), np.uint8)
        n = _L.rb_encode(self.h, T, p, _ptr(st), _ptr(out), out.size)
        if n < 0:
            raise ValueError(
                f"encode failed ({n})"
                + (": a channel that was constant in training has another value" if n <= -10 else "")
            )
        return out[:n].tobytes()

    def decode(self, blob, T, last=None, out=None):
        k = len(self.ch) if last is None else last + 1
        if not 0 < k <= len(self.ch):
            raise ValueError("no such channel")
        out = out or [np.empty(T, np.float64 if c.wide else c.dtype) for c in self.ch[:k]]
        dst = [np.empty(T, np.float32) if c.wide else x for x, c in zip(out, self.ch)]
        st = np.array([x.strides[0] for x in dst], np.int64)
        b = np.frombuffer(blob, np.uint8)
        rc = _L.rb_decode(self.h, _ptr(b), b.size, T, (_P * k)(*[_ptr(x) for x in dst]), _ptr(st), k - 1)
        if rc:
            raise ValueError("damaged block")
        for x, y, c in zip(out, dst, self.ch):
            if x is not y:
                _L.rb_widen(T, _ptr(y), c.wide, _ptr(x), x.strides[0])
        return out

    def decode_many(self, data, at, size, T, row, out, crc=True, threads=None, force=0):
        """Decode many blocks at once: eight side by side in the elements of a vector (AVX2 or AVX-512), and the work shared by threads.

        Block i is data[at[i]:at[i] + size[i]] and holds T[i] rows, which go to out[c][row[i]:row[i] + T[i]] for every channel c. An
        entry of `out` may be None (not wanted), have any stride, and for int64 channels be of a shorter integer type or bool.
        Returns (ok, crc) per block; crc is that of the coded values of all channels in `out`, one after another. `force`: 1 no vectors, 2 no AVX-512."""
        k = len(out)
        n = len(T)
        if not 0 < k <= len(self.ch):
            raise ValueError("no such channel")
        data = np.frombuffer(data, np.uint8)
        at, size, T, row = (np.asarray(x, np.int64) for x in (at, size, T, row))
        kind = np.zeros(k, np.int32)
        by = np.array([c.wide for c in self.ch[:k]], np.float64)
        dst = np.zeros(k, np.uint64)
        stride = np.zeros(k, np.int64)
        if n and (at.min() < 0 or size.min() < 0 or (at + size).max() > data.size or T.min() < 1 or row.min() < 0):
            raise ValueError("bad block list")
        rows = int((row + T).max()) if n else 0
        for i, (x, c) in enumerate(zip(out, self.ch)):
            kind[i] = int(c.wide != 0)
            if x is None:
                continue
            if x.ndim != 1 or len(x) < rows or not x.flags.writeable:
                raise ValueError("an output is too short or read-only")
            if c.dtype == np.int64:
                if x.dtype.kind not in "iub":
                    raise ValueError("wrong type of output")
                kind[i] = {8: 0, 4: 2, 2: 3, 1: 4}[x.itemsize]
            elif x.dtype != (np.float64 if c.wide else c.dtype):
                raise ValueError("wrong type of output")
            dst[i] = _ptr(x)
            stride[i] = x.strides[0]
        o = np.argsort(T, kind="stable")
        src = (_ptr(data) + at[o]).astype(np.uint64)
        size, T, row = size[o], T[o], row[o]
        sums = np.zeros(n, np.uint32)
        status = np.full(n, -1, np.int32)
        turn = np.zeros(1, np.int64)
        codes = []

        def work():
            codes.append(
                _L.rb_many(
                    self.h,
                    n,
                    _ptr(src),
                    _ptr(size),
                    _ptr(T),
                    _ptr(row),
                    _ptr(dst),
                    _ptr(stride),
                    _ptr(kind),
                    _ptr(by),
                    k - 1,
                    _ptr(sums) if crc else None,
                    _ptr(status),
                    _ptr(turn),
                    force,
                )
            )

        cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        threads = max(
            1, min(cores if threads is None else int(threads), n, 1 + int(T.sum()) * k // 50000)
        )  # a thread is worth its start from about 50000 values
        team = [threading.Thread(target=work) for _ in range(threads - 1)]
        for t in team:
            t.start()
        work()
        for t in team:
            t.join()
        if len(codes) != threads or any(codes):
            raise MemoryError("decoding failed") if -3 in codes else ValueError("invalid model")
        back = np.empty_like(o)
        back[o] = np.arange(n)
        return status[back] == 0, sums[back]

    # ------------------------------------------------------------ the model as bytes
    def tobytes(self):
        ints_, dbl, tabs, pool = [len(self.ch)], [], [], {}
        for c in self.ch:
            ints_ += [
                c.mode + 4 * (c.wide != 0) + 8 * (c.wide not in (0, 1)),
                DT[c.dtype.name],
                c.shift,
                int(c.cval),
                c.uo + 2 * c.carry + 4 * c.mv,
                c.uc + 2 * c.omin,
                len(c.cross),
                0 if c.freq is None else len(c.freq),
            ]
            if c.wide not in (0, 1):
                dbl.append(c.wide)
            if c.mode == CONST:
                continue
            dbl += [
                c.bias,
                c.base,
                *c.w,
                *[w for _, _, w in c.cross],
                *([c.unit] if c.mv else []),
                *(c.grid[:2] if c.mode == GRID else []),
            ]
            ints_ += [x for j, l, _ in c.cross for x in (j, l)]
            m = c.map.astype(int)
            ch = np.flatnonzero(np.diff(m)) + 1
            ints_ += [len(ch), int(m[0])]
            ints_ += [int(x) for i in ch for x in (i, m[i])]
            ints_ += [pool.setdefault(f.tobytes(), len(pool)) for f in c.freq]  # channels share equal tables
            if c.mode == TABLE:
                tabs.append(_pack_table(c.table, c.dtype))
        ints_.append(len(pool))
        for f in pool:
            f = np.frombuffer(f, np.uint16)
            nz = np.flatnonzero(f)
            ints_ += [len(nz), *np.diff(nz, prepend=0).tolist(), *f[nz].tolist()]
        a = np.array(ints_, np.int64)
        small = np.clip(a, -(2**31), 2**31 - 1)
        big = np.flatnonzero(small != a)
        parts = [
            ints.encode(small.astype(np.int32)),
            struct.pack("<q", len(big)) + big.astype(np.int64).tobytes() + a[big].tobytes(),
            np.array(dbl, np.float64).tobytes(),
            *tabs,
        ]
        return (
            struct.pack("<I", len(parts))
            + b"".join(struct.pack("<Q", len(p)) for p in parts)
            + struct.pack("<I", a.size)
            + b"".join(parts)
        )

    @classmethod
    def frombytes(cls, b):
        (n,) = struct.unpack_from("<I", b)
        ln = struct.unpack_from(f"<{n}Q", b, 4)
        (size,) = struct.unpack_from("<I", b, 4 + 8 * n)
        at = 8 + 8 * n
        parts = []
        for x in ln:
            parts.append(b[at : at + x])
            at += x
        a = ints.decode(parts[0], np.int32, (size,)).astype(np.int64)
        (k,) = struct.unpack_from("<q", parts[1])
        big = np.frombuffer(parts[1], np.int64, 2 * k, 8)
        a[big[:k]] = big[k:]
        a = a.tolist()
        dbl = np.frombuffer(parts[2], np.float64).tolist()
        p = 1
        q = 0
        tabs = iter(parts[3:])
        out = []
        for _ in range(a[0]):
            mode, dt, shift, cval, uo, uc, nc, nt = a[p : p + 8]
            p += 8
            mode, wide, scaled = mode & 3, float(mode >> 2 & 1), mode >> 3
            if scaled:
                wide = dbl[q]
                q += 1
                if scaled != 1 or not 0 < wide < math.inf:
                    raise ValueError("invalid model")
            c = Channel(
                mode=mode,
                wide=wide,
                dtype=DTN[dt],
                shift=shift,
                cval=cval,
                uo=uo & 1,
                uc=uc & 1,
                carry=uo >> 1 & 1,
                mv=uo >> 2 & 1,
                omin=uc >> 1,
            )
            out.append(c)
            if mode == CONST:
                continue
            c.bias, c.base = dbl[q : q + 2]
            c.w = np.array(dbl[q + 2 : q + 5])
            w = dbl[q + 5 : q + 5 + nc]
            q += 5 + nc
            if c.mv:
                c.unit = dbl[q]
                q += 1
            if mode == GRID:
                c.grid = (*dbl[q : q + 2], cval)
                q += 2
            c.cross = [(a[p + 2 * i], a[p + 2 * i + 1], w[i]) for i in range(nc)]
            p += 2 * nc
            k, v = a[p : p + 2]
            p += 2
            m = np.full(256, v, np.uint8)
            for _ in range(k):
                m[a[p] :] = a[p + 1]
                p += 2
            c.map = m
            c.freq = a[p : p + nt]
            p += nt
            if mode == TABLE:
                c.table = _unpack_table(next(tabs), c.dtype)
        pool = np.zeros((a[p], 256), np.uint16)
        p += 1
        for f in pool:
            k = a[p]
            f[np.cumsum(a[p + 1 : p + 1 + k])] = a[p + 1 + k : p + 1 + 2 * k]
            p += 1 + 2 * k
        for c in out:
            if c.mode != CONST:
                c.freq = np.ascontiguousarray(pool[np.array(c.freq, np.int64)])
        return cls(out)


def _grid(g, n, dt):
    """the values number n of a grid (ref, step, form), as ordered integers"""
    ref, step, form = g
    return _ord((n * step if form else ref + n * step).astype(dt))


def _simplest(lo, hi):
    """the fraction with the smallest denominator in [lo, hi] (Stern-Brocot) as a float, and numerator x denominator"""
    from fractions import Fraction as Fr

    if lo <= 0 <= hi:
        return 0.0, 0
    if hi < 0:
        v, k = _simplest(-hi, -lo)
        return -v, k

    def go(a, b, k=0):
        f = a.numerator // a.denominator
        if a == f:
            return Fr(f)
        if b >= f + 1:
            return Fr(f + 1)
        return f + 1 / go(1 / (b - f), 1 / (a - f), k + 1)

    f = go(Fr(lo), Fr(hi))
    return float(f), abs(f.numerator) * f.denominator


def _exact_line(u, n, ref, step):
    """(ref, step) with float32(ref + n * step) == u for every distinct value u, or None.

    A float32 u is written for every real number between the midpoints to its two neighbours. So each value bounds a
    straight line from both sides, and all lines that pass form a small convex region in (ref, step). Its widest place
    is found by golden-section search (the width is concave in the step); then the simplest fractions that still pass
    are preferred, because calibrations are usually such numbers, and they stay right for values not seen yet."""
    mid = int(n[len(n) // 2])
    k = (n - mid).astype(np.float64)
    r0 = ref + mid * step
    v = u.astype(np.float64)
    e = v - (r0 + k * step)
    lo = (np.nextafter(u, np.float32(-np.inf)).astype(np.float64) - v) / 2 + e
    hi = (np.nextafter(u, np.float32(np.inf)).astype(np.float64) - v) / 2 + e
    width = lambda d: (hi - k * d).min() - (lo - k * d).max()
    R = 8 * float((hi - lo).max() + np.abs(e).max()) / max(1.0, float(np.abs(k).max()))
    a, b = -R, R
    g = (5**0.5 - 1) / 2
    for _ in range(80):
        c, d = b - g * (b - a), a + g * (b - a)
        if width(c) >= width(d):
            b = d
        else:
            a = c
    best = (a + b) / 2
    slack = 1e-6 * float((hi - lo).max())  # exact half-way cases touch the border: checked below
    if width(best) < -slack:
        return None

    def edge(out):
        x, y = best, out
        for _ in range(60):
            z = (x + y) / 2
            if width(z) >= -slack:
                x = z
            else:
                y = z
        return x

    ok = lambda r, s: np.array_equal((r + n.astype(np.float64) * s).astype(np.float32), u)
    s0, s1 = step + edge(-R), step + edge(R)
    frac, size = _simplest(s0, s1)
    f = np.float32(s0)
    near = []
    for _ in range(32):  # steps that are float32 numbers themselves, such as float32(pi) / 2048
        if float(f) > s1:
            break
        if float(f) >= s0:
            near.append(float(f))
        f = np.nextafter(f, np.float32(np.inf))
    for st in ([frac, *near] if size < 1 << 22 else [*near, frac]) + [step + best]:
        d = st - step
        A, B = r0 + (lo - k * d).max() - mid * st, r0 + (hi - k * d).min() - mid * st
        if A > B + 2 * slack:
            continue
        A, B = min(A, B), max(A, B)
        for r in ([0.0] if A - slack <= 0 <= B + slack else []) + [_simplest(A, B)[0], (A + B) / 2]:
            if ok(r, st):
                return r, st
    return None


def _find_grid(x, u):
    """(ref, step, form) when 99 % of the rows are one rounding of ref + n * step, else None.

    The first guess comes from mlcodec.rules on the DISTINCT values (rare values count as much as frequent ones)."""
    v = _unord(u, x.dtype)
    r = rules.detect(v) or rules.detect(x)
    if r is None:
        return None
    ref, step = float(r["ref"]), float(r["step"])
    if not step > 0:
        return None
    ref = 0.0 if r["form"] else ref
    form = int(r["form"])
    n = np.rint((_clean(v) - ref) / step)
    if np.abs(n).max() >= 1 << 50 or np.ptp(n) < 2:
        return None
    n = n.astype(np.int64)
    if x.dtype == np.float32 and np.isfinite(v).all():
        t = _exact_line(v, n, ref, step)
        if t is not None:
            ref, step = t
            form = 0
    g = (ref, step, form)
    w = _clean(x)
    return g if np.mean(_grid(g, np.rint((w - ref) / step), x.dtype) == _ord(x)) >= 0.99 else None


def _pack_table(t, dt):
    """sorted distinct values: through mlcodec.rules or as differences, whichever is shorter"""
    d = np.diff(t)
    g = ints.encode(d) if d.size else b""
    b = b"D" + struct.pack("<qq", t.size, int(t[0])) + g
    if dt != np.int64:
        r = b"R" + rules.encode(_unord(t, dt), threads=1)
        b = min(b, r, key=len)
    return b


def _unpack_table(b, dt):
    if b[:1] == b"R":
        return np.array(_ord(np.ascontiguousarray(rules.decode(b[1:], threads=1))))
    n, first = struct.unpack_from("<qq", b, 1)
    d = ints.decode(b[17:], np.int64, (n - 1,)) if n > 1 else np.zeros(0, np.int64)
    return first + np.r_[0, np.cumsum(d)]


# ================================================================ training
def _bl(z):
    return np.where(z > 0, np.frexp(z.astype(np.float64))[1], 0)


def _tokens(res):
    z = np.where(res >= 0, 2.0 * res, -2.0 * res - 1)
    b = _bl(z)
    top = (np.floor(z * 0.5 ** np.maximum(b - 3, 0))).astype(np.int64) & 3
    k = np.where(z < 16, z, 16 + (b - 5) * 4 + top).astype(np.int64)
    far = k >= ESC  # beyond 64 bits: escape
    return np.where(far, ESC, k), np.where(far, 64, np.where(z < 16, 0, b - 3)), np.where(far, 16, b)


def _bits(tok, raw, ctx):
    k = ctx * 256 + tok
    n = np.bincount(k, minlength=1)
    n = np.pad(n, (0, -len(n) % 256)).reshape(-1, 256).astype(np.float64)
    s = n.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nansum(np.where(n > 0, n * np.log2(n / s), 0))
    return h + raw.sum() + 5 * np.count_nonzero(n)


def _merged(tok, raw, ctx):
    """bits with the contexts merged as in the final model"""
    N = _cluster(np.bincount(ctx * 256 + tok, minlength=65536).reshape(256, 256))[1]
    s = N.sum(1, keepdims=True)
    return float(
        (
            np.where(s > 0, s * np.log2(np.maximum(s, 1)), 0).sum()
            - np.where(N > 0, N * np.log2(np.maximum(N, 1)), 0).sum()
        )
        + 9 * np.count_nonzero(N)
        + raw.sum()
    )


def _merge(N, most):
    """groups of rows of counts, merged while that saves bits (a table entry costs about 9 bits in the header)"""
    lg = lambda n: np.where(n > 0, n * np.log2(np.maximum(n, 1)), 0).sum(-1)
    cost = lambda n: lg(n.sum(-1, keepdims=True)) - lg(n) + 9.0 * np.count_nonzero(n, axis=-1)
    N = N.astype(np.float64)
    g = [[i] for i in range(len(N))]
    c = cost(N)
    D = np.stack([cost(N + n) - c - x for n, x in zip(N, c)])
    np.fill_diagonal(D, np.inf)
    while len(g) > 1:
        i, j = np.unravel_index(np.argmin(D), D.shape)
        if D[i, j] >= 0 and len(g) <= most:
            break
        i, j = min(i, j), max(i, j)
        g[i] += g[j]
        del g[j]
        N[i] += N[j]
        N = np.delete(N, j, 0)
        c[i] = cost(N[i])
        c = np.delete(c, j)
        D = np.delete(np.delete(D, j, 0), j, 1)
        D[i] = D[:, i] = cost(N + N[i]) - c - c[i]
        D[i, i] = np.inf
    return g, N


def _share(chans, tables, most=400):
    """tables of similar channels become one; at most `most` tables are compared at a time"""
    live = [h for h, n in zip(chans, tables) if n is not None]
    tables = [n for n in tables if n is not None]
    at = 0
    while at < len(live):
        end = at + 1
        while end < len(live) and sum(map(len, tables[at : end + 1])) <= most:
            end += 1
        g, N = _merge(np.concatenate(tables[at:end]), 1 << 30)
        where = np.empty(sum(map(len, g)), int)
        k = 0
        for i, x in enumerate(g):
            where[x] = i
        F = np.stack([_freq(x) for x in N])
        for h, n in zip(live[at:end], tables[at:end]):
            w = where[k : k + len(n)]
            k += len(n)
            order = {}
            h.map = np.array([order.setdefault(int(x), len(order)) for x in w[h.map]], np.uint8)
            h.freq = np.ascontiguousarray(F[list(order)])
        at = end


def _cluster(H, most=64):
    """contexts -> tables: (map of 256, counts per table)"""
    use = np.flatnonzero(H.sum(1))
    if not len(use):
        return np.zeros(256, np.uint8), np.ones((1, 256))
    g, N = _merge(H[use], most)
    g = [[int(use[i]) for i in x] for x in g]
    m = np.zeros(256, int)
    known = np.zeros(256, bool)
    for k, x in enumerate(g):
        m[x] = k
        known[x] = True
    kn = np.flatnonzero(known)  # contexts never seen: the table of the nearest seen one
    for i in np.flatnonzero(~known):
        m[i] = m[kn[np.argmin(np.abs(kn // 16 - i // 16) * 2 + np.abs(kn % 16 - i % 16))]]
    order = {}
    m = np.array([order.setdefault(x, len(order)) for x in m])
    N = N[sorted(order, key=order.get)]
    return m.astype(np.uint8), N


def _freq(n):
    """12-bit frequencies: every seen token and the escape at least 1"""
    n = n.copy()
    n[ESC] += 0.5
    f = np.where(n > 0, np.maximum(1, np.floor(n * 4096 / n.sum())), 0).astype(int)
    while f.sum() != 4096:
        d = 4096 - f.sum()
        k = np.where(f > (1 if d < 0 else 0))[0]
        gain = n[k] * np.log2(1 + np.sign(d) / f[k]) if d > 0 else n[k] * np.log2(f[k] / (f[k] - 1))
        i = k[np.argsort(-gain if d > 0 else gain)[: max(1, min(abs(d), len(k) // 4))]]
        f[i] += np.sign(d)
    if f.max() == 4096:
        k = int(np.argmax(f))
        f[k] = 4095
        f[ESC if k != ESC else 0] = 1  # one token only: the coder needs every frequency below 4096
    return f.astype(np.uint16)


def _lad(F, y, more=0):
    """least absolute error by reweighted least squares; `more` rounds go on towards the least sum of log |error|, which is nearer to the cost in bits"""
    s = np.sqrt((F * F).mean(0)) + 1e-300
    A = F / s
    w = np.ones(len(y))
    co = None
    for i in range(5 + more):
        Aw = A * w[:, None]
        G = Aw.T @ A
        G[np.diag_indices(len(G))] += 1e-9 * np.trace(G) / len(G) + 1e-300
        try:
            co = np.linalg.solve(G, Aw.T @ y)
        except np.linalg.LinAlgError:
            return np.zeros(len(s))
        if not np.isfinite(co).all():
            return np.zeros(len(s))
        r = np.abs(y - A @ co)
        w = 1 / (r + 0.1 * np.median(r) + 1e-3 * r.mean() + 1e-300)
        if i >= 4 and more:
            w = w ** min(1.9, 1 + 0.05 * (i - 3))
        w /= w.mean()
    return co / s


def _free(v, edges, w, bias, cross, val, base, rounds=6):
    """Weights for the carry mode: the prediction runs on its own, unrounded, from the first rows of every block, and the weights
    are corrected (Gauss-Newton) until that run follows the data. Returns (w, bias, cross) or None when the data does not obey."""
    ln = np.diff(edges)
    ok = np.flatnonzero(ln > 8)
    ok = ok[np.argsort(-ln[ok])[:256]]
    if not len(ok):
        return None
    a = edges[ok]
    T = int(min(ln[ok].max(), 2000))
    n = np.minimum(ln[ok], T)
    E = len(ok)
    t = np.arange(T)
    live = t[None] < n[:, None]
    row = np.minimum(t[None], n[:, None] - 1) + a[:, None]
    S = v[row]
    F = [val[j][np.maximum(row - l, a[:, None])] for j, l, _ in cross]
    K = len(F)
    q = np.array([*w, *[x for _, _, x in cross]])
    k0 = 3
    use = np.r_[np.array(w) != 0, np.ones(K, bool)]
    last = np.inf
    ulp = float(np.median(np.spacing(np.abs(S[live]).astype(np.float32))))
    for _ in range(rounds):
        P = np.zeros((E, T))
        J = np.zeros((E, T, 3 + K))
        P[:, :k0] = S[:, :k0]
        for i in range(k0, T):
            lag = P[:, i - 3 : i][:, ::-1]
            f = np.concatenate([lag, np.stack([x[:, i] for x in F], 1)], 1) if K else lag
            P[:, i] = f @ q + bias
            J[:, i] = f + q[0] * J[:, i - 1] + q[1] * J[:, i - 2] + q[2] * J[:, i - 3]
        m = live.copy()
        m[:, :k0] = False
        r = (S - P)[m]
        if not np.isfinite(r).all() or not np.isfinite(J).all():
            return None
        err = float(np.sqrt(np.mean(r * r)))
        if err > 0.7 * last:
            break  # no longer converging
        last = err
        good = q.copy()
        A = J[m][:, use]
        sc = np.sqrt((A * A).mean(0)) + 1e-300
        d = np.linalg.lstsq(A / sc, r, rcond=1e-13)[0] / sc
        q = q.copy()
        q[use] += d
    if last > 4 * ulp:
        return None
    return good[:3], bias, [(j, l, float(x)) for (j, l, _), x in zip(cross, good[3:])]


def _sparse(v, edges, w, bias, cross, val, base, rows, lagrow, few):
    """drop the terms of an almost exact fit that do not matter, so that the run is well determined"""
    y = v[rows][few]
    L = [(None, k + 1) for k in range(3)] + [(j, l) for j, l, _ in cross]
    col = lambda j, l: (v if j is None else val[j])[lagrow[l]][few]
    A = np.stack([col(j, l) for j, l in L], 1)
    keep = list(range(len(L)))
    fit = lambda k: np.linalg.lstsq(A[:, k], y, rcond=1e-14)[0]
    rms = lambda k: float(np.sqrt(np.mean((y - A[:, k] @ fit(k)) ** 2)))
    full = rms(keep)
    while len(keep) > 1:
        k = next(
            (
                k
                for k in sorted(keep, key=lambda k: -L[k][1])
                if rms([x for x in keep if x != k]) <= 1.5 * full + 1e-12 * float(np.abs(y).max())
            ),
            None,
        )
        if k is None:
            break
        keep.remove(k)  # the longest delay first
    c = fit(keep)
    w = np.zeros(3)
    out = []
    for k, x in zip(keep, c):
        if k < 3:
            w[k] = x
        else:
            out.append((*L[k], float(x)))
    return w, 0.0, sorted(out)


def train(X, edges, sample_rows=32768, max_terms=6, seed=0, cross=True):
    """see the module text. Numbers near the limits of float64 may overflow while candidates are fitted; those lose."""
    with np.errstate(all="ignore"):
        return _train(X, edges, sample_rows, max_terms, seed, cross)


def _train(X, edges, sample_rows, max_terms, seed, cross):
    X = [np.ascontiguousarray(x) for x in X]
    slim, by = [], []
    for x in X:
        y, u = None, 1.0
        if x.dtype == np.float64:
            y = _narrow(x)
            if y is None and (u := units.find(x)):
                y = _narrow(x, u)
        slim.append(y)
        by.append(u)
    X = [x if y is None else y for x, y in zip(X, slim)]
    edges = np.asarray(edges, np.int64)
    T = len(X[0])
    C = len(X)
    rng = np.random.default_rng(seed)
    for x in X:
        if x.dtype.name not in DT:
            raise TypeError(f"channels must be float32, float64 or int64, not {x.dtype}")
    pick = rng.permutation(len(edges) - 1)
    n = np.cumsum(np.diff(edges)[pick])
    pick = np.sort(pick[: int(np.searchsorted(n, sample_rows)) + 1])
    rows = np.concatenate([np.arange(edges[i], min(edges[i + 1], edges[i] + sample_rows)) for i in pick])
    start = np.concatenate([np.full(min(edges[i + 1], edges[i] + sample_rows) - edges[i], edges[i]) for i in pick])
    n = len(rows)
    scale = T / n
    first = rows == start
    later = np.flatnonzero(~first)
    lagrow = [np.maximum(rows - k, start) for k in range(MAXLAG)]
    few = later if len(later) <= 6000 else np.sort(rng.choice(later, 6000, replace=False))
    fitr = later if len(later) <= 16384 else np.sort(rng.choice(later, 16384, replace=False))
    chans = []
    val = []
    prevb = None
    Z = []
    LAGS = list(range(0, 13)) + [14, 16, 18, 20, 24, 28]
    for c, x in enumerate(X):
        o = _ord(x)
        u = np.unique(o)
        if len(u) == 1:
            chans.append(Channel(dtype=x.dtype, cval=int(u[0])))
            val.append(None)
            Z.append(None)
            continue
        v = _clean(x)
        val.append(v)
        base = float(np.median(v[edges[:-1]]))
        y = v[rows]
        l1, l2, l3 = (v[lagrow[k]] for k in (1, 2, 3))
        cand = [("last", [1, 0, 0], 0.0, []), ("line", [2, -1, 0], 0.0, [])]

        def own_fit(extra, more=0):
            F = np.stack([l2 - l1, l3 - l1, np.ones(n)] + extra, 1)
            if len(fitr) < 16:
                return np.zeros(F.shape[1])
            return _lad(F[fitr], (y - l1)[fitr], more)

        co = own_fit([])
        cand.append(("own", [1 - co[0] - co[1], co[0], co[1]], co[2], []))
        if cross and len(few) > 16 and any(z is not None for z in Z):
            r = (y - l1 - co[0] * (l2 - l1) - co[1] * (l3 - l1) - co[2])[few]
            r = r - np.median(r)
            r = np.clip(r, *(np.quantile(r, [0.02, 0.98]) if np.ptp(r) else (0, 0)))
            live = [j for j in range(c) if Z[j] is not None]
            score = np.stack([np.abs(r @ Z[j]) for j in live]) / (
                np.linalg.norm(r) + 1e-300
            )  # earlier channels x delays
            top = []
            for k in np.argsort(-score, axis=None)[:200]:
                j, l = np.unravel_index(k, score.shape)
                j = live[j]
                l = LAGS[l]
                if sum(a == j for a, _ in top) < 2 and all(a != j or abs(b - l) > 1 for a, b in top):
                    top.append((j, l))
                if len(top) >= max_terms:
                    break
            # difference to a channel in the same units: action and state of one joint
            gap = [
                (
                    abs(np.corrcoef(r, (val[j][lagrow[1]] - l1)[few])[0, 1])
                    if np.ptp((val[j][lagrow[1]] - l1)[few])
                    else 0,
                    j,
                )
                for j in live
            ]
            lev = [j for _, j in sorted(gap, reverse=True)[:2]]
            terms = [(j, l) for j, l in top] + [(j, l + 1) for j, l in top if l + 1 < MAXLAG]
            terms = list(dict.fromkeys(terms))
            anchor = [(j, max(1, min([l for a, l in top if a == j], default=1))) for j in lev]
            G = [val[j][lagrow[l]] - val[j][lagrow[min(l + 1, MAXLAG - 1)]] for j, l in terms] + [
                val[j][lagrow[l]] - l1 for j, l in anchor
            ]
            for more in (0, 30):
                q = own_fit(G, more)
                w = [1 - q[0] - q[1] - sum(q[3 + len(terms) :]), q[0], q[1]]
                acc = {}
                for (j, l), a in zip(terms, q[3:]):
                    acc[(j, l)] = acc.get((j, l), 0) + a
                    m = (j, min(l + 1, MAXLAG - 1))
                    acc[m] = acc.get(m, 0) - a
                for (j, l), a in zip(anchor, q[3 + len(terms) :]):
                    acc[(j, l)] = acc.get((j, l), 0) + a
                cand.append(("cross", w, q[2], [(j, l, a) for (j, l), a in sorted(acc.items()) if a]))
            i = few[:512]
            same = [(float(np.mean(val[j][lagrow[l]][i] == y[i])), -l, j) for j in live for l in (0, 1)]
            if max(same)[0] > 0.5:
                s = max(same)
                cand.append(("copy", [0, 0, 0], 0.0, [(s[2], -s[1], 1.0)]))
        best = {}
        shift = int(min(np.bitwise_count((np.bitwise_or.reduce(o) & -np.bitwise_or.reduce(o)) - 1), 62))
        tables = [(u, 8 * len(_pack_table(u, x.dtype)), None)] if len(u) <= max(16, T // 3) else []
        g = _find_grid(x, u) if x.dtype != np.int64 and len(u) > 256 else None
        so = o[rows]
        tables = [
            (
                t,
                tb,
                g,
                (lambda q: q[:-1] * 0.5 + q[1:] * 0.5)(_clean(_unord(t, x.dtype))),
                np.searchsorted(t, so),
                float(np.median(np.diff(_clean(_unord(t, x.dtype))))),
            )
            for t, tb, _ in tables
        ]
        if g is not None:
            gn = np.rint((y - g[0]) / g[1])
            tables.append((None, 400, g, None, gn, g[1]))
            goff = _grid(g, gn, x.dtype) != so
        for _, w, b, cr in cand:
            if not np.isfinite([*w, b, *[a for _, _, a in cr]]).all():
                continue
            p = b + sum((a * val[j][lagrow[l]] for j, l, a in cr), np.zeros(n)) + w[0] * l1 + w[1] * l2 + w[2] * l3
            p[first] = b + sum(a * (val[j][rows[first]] if l == 0 else chans[j].base) for j, l, a in cr) + sum(w) * base
            if x.dtype == np.int64:
                op = np.rint(np.clip(np.nan_to_num(p), -9e18, 9e18)).astype(np.int64)
            else:
                with np.errstate(over="ignore"):
                    op = _ord(np.nan_to_num(p).astype(x.dtype))
            for tab in [*tables, None]:
                mode = BITS if tab is None else GRID if tab[2] else TABLE
                res = (
                    tab[4] - np.rint((p - tab[2][0]) / tab[2][1])
                    if mode == GRID
                    else tab[4] - np.searchsorted(tab[3], p, side="right")
                    if mode == TABLE
                    else (so >> shift).astype(np.float64) - (op >> shift).astype(np.float64)
                )
                near = np.abs(res) < 2**50 if mode == BITS else None
                if mode == BITS:
                    res = np.where(near, (so >> shift) - (op >> shift), res)  # exact where it matters
                tok, raw, bl_ = _tokens(res)
                if mode == GRID:
                    tok[goff] = ESC
                    raw[goff] = 8 * x.itemsize
                    bl_[goff] = 16
                if mode == TABLE:
                    off = tab[0][np.minimum(tab[4], len(tab[0]) - 1)] != so
                    tok[off] = ESC
                    raw[off] = 32 if x.dtype == np.float32 else 64
                    bl_[off] = 16
                b1 = np.r_[16, bl_[:-1]]
                b2 = np.r_[16, 16, bl_[:-2]]
                b1[first] = 16
                b2[first] = 16
                f2 = np.r_[False, first[:-1]]
                b2[f2] = 16
                m = np.minimum((b1 + b2) >> 1, 15)
                cx = [(1, 0, m * 16)] + (
                    [(1, 1, m * 16 + np.minimum(prevb, 15)), (0, 1, np.minimum(prevb, 15))] if prevb is not None else []
                )
                for uo, uc, k in cx:
                    e = _bits(tok, raw, k) * scale + (tab[1] if tab else 0) + 64 * len(cr)
                    if 0 not in best or e < best[0][0][0]:
                        best[0] = ((e, tab, w, b, cr, uo, uc, bl_, 0, 0, 1.0), tok, raw, k)
                # the other context: size and direction of the expected movement
                miss = np.abs(y - p)
                unit = tab[5] if tab else float(np.median(miss[miss > 0])) if (miss > 0).any() else 1.0
                if not (unit > 0 and np.isfinite(unit) and unit > 1e-307):
                    continue
                mvd = np.where(first, 0, (p - l1) / unit)
                neg = mvd < 0
                tm, rm, bm = _tokens(np.where(neg, -res, res))
                esc = tok == ESC
                tm[esc] = ESC
                rm[esc] = raw[esc]
                bm[esc] = 16
                b1 = np.r_[16, bm[:-1]]
                b2 = np.r_[16, 16, bm[:-2]]
                b1[first] = 16
                b2[first] = 16
                b2[f2] = 16
                m = np.minimum((b1 + b2) >> 1, 15)
                omin = max(int(np.median(m)) - 3, 0)
                pr = np.r_[0, np.where(esc, 0, np.sign(res))[:-1]]
                pr[first] = 0
                k = (
                    np.clip(m - omin, 0, 7) * 24
                    + (np.where(neg, -pr, pr).astype(np.int64) + 1) * 8
                    + np.digitize(np.abs(mvd), _MOVE)
                )
                e = _bits(tm, rm, k) * scale + (tab[1] if tab else 0) + 64 * len(cr) + 200
                if 1 not in best or e < best[1][0][0]:
                    best[1] = ((e, tab, w, b, cr, 1, 0, bm, 1, omin, unit), tm, rm, k)
        best = (
            min(
                best.values(),
                key=lambda q: _merged(*q[1:]) * scale + (q[0][1][1] if q[0][1] else 0) + 64 * len(q[0][4]),
            )[0]
            if len(best) > 1
            else best[0][0]
        )
        _, tab, w, b, cr, uo, uc, prevb, mv, omin, unit = best
        mode = BITS if tab is None else GRID if tab[2] else TABLE
        carry = 0
        if (
            mode == BITS and shift == 0 and x.dtype != np.int64 and len(few) > 64
        ):  # an almost exact fit: a computed signal?
            for _, w0, b0, c0 in cand[2:4]:
                p = (
                    b0
                    + sum((a * val[j][lagrow[l]] for j, l, a in c0), np.zeros(n))
                    + w0[0] * l1
                    + w0[1] * l2
                    + w0[2] * l3
                )
                if np.median(np.abs(p - y)[later]) > 1e-2 * np.median(np.abs(np.diff(v[rows])[later[1:] - 1]) + 1e-300):
                    continue
                deep = few[(rows - start)[few] >= max([3] + [l for _, l, _ in c0])]
                if len(deep) < 64:
                    continue
                s = _sparse(v, edges, w0, b0, c0, val, base, rows, lagrow, deep)
                f = _free(v, edges, *s, val, base)
                if f is None:
                    continue
                H2, plain = [], np.inf
                for cc in (
                    dict(w=np.array(w, float), bias=float(b), cross=cr, carry=0),
                    dict(w=np.array(f[0], float), bias=f[1], cross=f[2], carry=1),
                ):
                    mm = Model(
                        chans
                        + [
                            Channel(
                                mode=BITS, dtype=x.dtype, base=base, uo=uo, uc=uc, mv=mv, omin=omin, unit=unit, **cc
                            )
                        ],
                        tables=False,
                    )
                    for i in pick:
                        tk, cx_, rn = mm.scan([q[edges[i] : edges[i + 1]] for q in X[: c + 1]])
                        H2.append((tk[-1], rn[-1], cx_[-1]))
                    tk, rn, cx_ = (np.concatenate(z) for z in zip(*H2))
                    H2 = []
                    cc["cost"] = _bits(tk, rn.astype(np.int64), cx_.astype(np.int64)) + 64 * len(cc["cross"])
                    if cc["carry"] and cc["cost"] < plain:
                        w, b, cr, carry = cc["w"], cc["bias"], cc["cross"], 1
                    plain = cc["cost"]
                if carry:
                    break
        chans.append(
            Channel(
                mode=mode,
                dtype=x.dtype,
                shift=shift if mode == BITS else 0,
                bias=float(b),
                base=base,
                w=np.array(w, float),
                cross=cr,
                cval=tab[2][2] if mode == GRID else 0,
                table=tab[0] if tab else None,
                grid=tab[2] if tab else None,
                uo=uo,
                uc=uc,
                carry=carry,
                mv=mv,
                omin=omin,
                unit=unit,
            )
        )
        if cross and c < C - 1 and len(few) > 16:
            z = np.stack([v[lagrow[l]] - v[lagrow[l + 1]] for l in LAGS], 1)[few]
            z = z - np.median(z, 0)
            lo, hi = np.quantile(z, [0.02, 0.98], axis=0)
            wide = np.ptp(z, axis=0)
            z = np.where(hi > lo, np.clip(z, lo, hi), z)
            Z.append(np.where(wide > 0, z / (np.linalg.norm(z, axis=0) + 1e-300), 0).astype(np.float32))
        else:
            Z.append(None)
    # frequencies over all rows, block by block, with the coder's own scan
    m = Model(chans, tables=False)
    H = np.zeros((C, 65536), np.int32)
    for a, b in zip(edges[:-1], edges[1:]):
        tok, ctx, _ = m.scan([x[a:b] for x in X])
        k = ctx.astype(np.int64) * 256 + tok
        for c in range(C):
            if chans[c].mode != CONST:
                H[c] += np.bincount(k[c], minlength=65536)
    tables = [None] * C
    for c, h in enumerate(chans):
        if h.mode != CONST:
            h.map, tables[c] = _cluster(H[c].reshape(256, 256))
    _share(chans, tables)
    for c, y, u in zip(chans, slim, by):
        c.wide = 0.0 if y is None else u
    return Model(chans)
