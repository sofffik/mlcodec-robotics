"""Float data that is really whole numbers: the rule is found from the values alone, and only the whole numbers are kept.

    import mlcodec.rules as rules
    blob = rules.encode(a)            # a: float32 / float64
    b = rules.decode(blob)            # byte-identical to a
    print(rules.explain(a))            # what rule was found, or why not

A great deal of published float data is not really float. A star catalogue stores angles in units of 1/1000 mas, a
weather archive stores fields that came from 16-bit GRIB packing, a monitoring exporter stores counter increases
divided by one scrape window. Every value is then `reference + n * step` for a whole n, plus at most a few float steps
of rounding, and coding the n instead of the float is where the factors in this study came from (measured against the
best published coders: Silesia `sao` 2,110,072 bytes against OpenZL's trained 3,516,649 = -40 %; ARCO-ERA5 surface and
pressure-level fields 4.7-8.9 bits a value against 14-26 stored = -56..-72 %; SDSS -60.6 %; server-monitoring rates
-27.6 % against pcodec). Until now that front end lived in the study's own scripts; this is it as part of the package.

How the step is found (each of these three was a failure first):
  * from the smallest gaps between sorted distinct values, ignoring gaps below 1e-12 (float64) or 1e-9 (float32) of
    the largest value - those are float noise, not steps - then by least squares over every gap that is a small multiple of the first guess. A
    one-shot fit is not enough: on `sao` the first estimate is 4.6e-8 off, far too coarse for n up to 8.6e7.
  * anchored at the MEDIAN value and refined outward, doubling the reach. Anchoring at the minimum fails whenever the
    data has a sparse tail.
  * the rounding correction kept as ONE value per level when the data has levels (a packed weather field: every pixel
    on a level holds the same float), and per value otherwise. Near zero a float step is tiny, so a per-pixel
    correction would cost more than the whole numbers.

The search and the rebuild run in C (library fdlr, `src_c/fdlr.c`) when it is built, and in numpy otherwise; the numpy
code below is the reference the C code is tested against (same whole numbers, same bytes back).

Three rule forms are tried, the cheapest that rebuilds the input bit for bit is kept:
  * the decimal grid   value = T(n * g / M), M a power of ten times 1, 2 or 4: exact, no correction (`grid`)
  * offset             value = T(ref + n * step), n >= 0: data that is genuinely shifted (a packed weather field)
  * plain              value = T(n * step), n of either sign: data that was COMPUTED as a whole number times a unit (a
                       catalogue angle). It has its own step, fitted through the origin and then moved by up to 16
                       float steps to the neighbour that leaves the smallest corrections.
  * ranks              no rule at all: each value as its place among the distinct values, plus their ordered list
                       (`ranks`). Shorter than the rule whenever many of the rule's levels never occur, and the only
                       form that takes nan, infinities and levels that are not evenly spaced.

Beyond one array: `encode_each` codes every slice along the first axis with its own rule (the levels and hours of a
weather archive each have their own reference and step), on parallel threads; `encode_table` / `encode_records`
(`mlcodec/_tables.py`) code a monitoring table of rates and a file of fixed-size records.

What it does NOT do: it does not split a stream into rows, and it never returns a rule it has not verified by
rebuilding the whole input bit for bit.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""
import os
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from . import compress, decompress, ints, _fdlr

MAGIC = b"FDLRULE1"
SET_MAGIC = b"FDLRSET1"
VERSION = 4                                    # 2: the integer coder (stream code 201) may carry the whole numbers
                                               # 3: the stream ends with a CRC-32 of the original bytes, checked on decode
                                               # 4: the plain form with whole numbers of either sign and a level table
                                               #    that starts at the smallest of them; the decimal grid (body code 2);
                                               #    ranks in a value-ordered dictionary (body code 3); a list of
                                               #    exceptions before the body of the rest (body code 4)
_DT = {"float32": 1, "float64": 2}
_DTN = {v: k for k, v in _DT.items()}
NOISE = None                                   # gaps below this share of the largest value are float noise, not steps:
NOISE32, NOISE64 = 1e-9, 1e-12                 # the default by type (a float32 has no gap below 6e-8 of its value anyway;
                                               # a float64 computed in a few operations is within 1e-15 of its grid)
MAX_BITS = 40                                  # a rule whose whole numbers need more than this is not worth it


def _ordi(x):
    """floats as sign-magnitude integers, so that a one-step difference is a difference of 1 (in C when it is built)"""
    if x.dtype in (np.float64, np.float32) and _fdlr.available():
        return _fdlr.ordi(x)
    return _ordi_py(x)


def _ordi_py(x):
    w = 8 if x.dtype == np.float64 else 4
    v = np.ascontiguousarray(x).view(np.int64 if w == 8 else np.int32).astype(np.int64)
    top = np.int64(0x7FFFFFFFFFFFFFFF if w == 8 else 0x7FFFFFFF)
    return np.where(v < 0, -(v & top) - 1, v)


def _unordi(o, dtype):
    if np.dtype(dtype) in (np.float64, np.float32) and _fdlr.available():
        return _fdlr.unordi(o, dtype)
    return _unordi_py(o, dtype)


def _unordi_py(o, dtype):
    w = 8 if np.dtype(dtype) == np.float64 else 4
    if w == 8:
        u = np.where(o < 0, ((-(o + 1)) | np.uint64(1 << 63).astype(np.int64)) , o)
        return u.astype(np.int64).view(np.float64)
    u = np.where(o < 0, ((-(o + 1)) | 0x80000000) - (1 << 32), o)
    return u.astype(np.int32).view(np.float32)


def _noise(v, noise):
    return float(noise) if noise is not None else (NOISE64 if v.dtype == np.float64 else NOISE32)


def _polish(v, n, s0):
    """the neighbour of s0 (up to 16 float steps either way) that leaves the smallest corrections on up to 4096 values"""
    idx = np.arange(0, v.size, max(1, v.size // 4096)); vo = _ordi(v[idx]); nf = n[idx].astype(np.float64)
    sb = int(np.float64(s0).view(np.int64)); best = None
    for t in range(33):
        j = (t + 1) // 2 * (1 if t & 1 else -1)            # 0, 1, -1, 2, -2, ...
        s = float(np.int64(sb + j).view(np.float64))
        score = float(np.abs(vo - _ordi((nf * s).astype(v.dtype))).astype(np.float64).sum())
        if best is None or score < best[0]:
            best = (score, s)
        if score == 0:
            break
    return best[1]


def detect_py(a, noise=NOISE, max_bits=MAX_BITS):
    """The numpy reference of the step search (the C library does the same and is tested against it).

    -> dict(ref, step, form, nmin, n, corr, levels) or None. form 0: a == dtype(ref + n*step) + corr float steps, n >= 0.
    form 1: a == dtype(n*step) + corr, n of either sign. corr is one value per position, or with `levels` a table indexed
    by n - nmin. Verified before it is returned: the rule rebuilds every value of `a` bit for bit."""
    v = np.ascontiguousarray(a)
    if v.dtype not in (np.float32, np.float64) or v.size < 16:
        return None
    noise = _noise(v, noise)
    x = v.astype(np.float64).ravel()
    if not np.isfinite(x).all():
        return None
    u = np.unique(x)
    if len(u) < 8:                             # too few distinct values to find a step from their gaps
        return None
    g = np.diff(u)
    big = max(float(np.abs(u).max()), 1e-300)
    gs = np.sort(g[g > noise * big])
    if len(gs) < 4:
        return None
    anchor = float(u[len(u) // 2])             # the dense middle, not the minimum
    y = x - anchor
    ay = np.abs(y)
    # Candidates for the step: the median of the smallest gaps over 1..4 (robust where float32 rounding leaves each gap
    # a little off), then - for a table that is sparse on its grid - each of the 12 smallest distinct gaps over 1..8,
    # kept only if nine tenths of the 50 smallest gaps are whole multiples of it.
    g50 = gs[:50]
    cands = [float(np.median(g50)) / k for k in (1, 2, 3, 4)]
    for q in np.unique(g50)[:12]:
        cands += [float(q) / k for k in range(1, 9)]
    for ci, st in enumerate(cands):
        if not st > 0:
            continue
        if ci >= 4:
            f = g50 / st
            q = np.rint(f)
            if 10 * int(((q >= 1) & (np.abs(f - q) < 0.2)).sum()) < 9 * len(g50):
                continue
        kk = np.rint(g / st)
        for lim in (16, 256, 4096):                # small multiples: up to 16 steps; wider only when too few are
            use = (kk >= 1) & (kk <= lim)
            if use.sum() >= 4:
                break
        if use.sum() < 4:
            continue
        st = float(g[use] @ kk[use] / (kk[use] @ kk[use]))
        if not st > 0:
            continue
        m, ok = 64.0, True
        while True:                            # refine on the small values first, then ever further out
            sel = ay <= st * m
            n = np.rint(y[sel] / st)
            if 10 * int((np.abs(y[sel] / st - n) > 0.25).sum()) > n.size:   # a tenth of the reach off the grid: no grid
                ok = False
                break
            if (n != 0).any():
                st = float(y[sel] @ n / (n @ n))
            if sel.all():
                break
            m *= 2
            if m > 2.0 ** 40 or not st > 0:
                ok = False
                break
        if not ok or not st > 0:
            continue
        n = np.rint(y / st)
        if not np.abs(y / st - n).max() <= 0.25:   # not a grid
            continue
        nb, xb = float(n.mean()), float(x.mean())  # joint refit of step and reference
        sqq = float((n - nb) @ (n - nb))
        if not sqq > 0:
            continue
        s2 = float((n - nb) @ (x - xb) / sqq)
        r2 = xb - s2 * nb
        if not s2 > 0:
            continue
        n = np.rint((x - r2) / s2)
        forms = []
        if int(n.max() - n.min()).bit_length() <= max_bits:
            forms.append((0, float(r2 + n.min() * s2), float(s2), (n - n.min()).astype(np.int64), 0))
        # The plain form fits data that was COMPUTED as a whole number times a unit (a star catalogue angle), where
        # fl(n*s) is the stored value to a few float steps while fl(R + n*s) is a few hundred thousand away - at float64
        # a fitted reference is never accurate enough. It needs its own step, fitted through the origin (the step of the
        # offset fit left corrections of up to 594 float steps on the catalogue's declinations, its own leaves 20), and
        # whole numbers of either sign (declinations and proper motions are signed).
        n0 = np.rint(x / s2)
        if np.abs(x / s2 - n0).max() < 0.25 and int(np.abs(n0).max()).bit_length() <= max_bits:
            s0, good = float(s2), True
            for _ in range(3):
                q = np.rint(x / s0)
                snn = float(q @ q)
                if not snn > 0:
                    good = False
                    break
                s0 = float(x @ q / snn)
                if not s0 > 0:
                    good = False
                    break
            if good:
                q = np.rint(x / s0)
                if np.abs(x / s0 - q).max() < 0.25 and int(np.abs(q).max()).bit_length() <= max_bits:
                    n1 = q.astype(np.int64)
                    forms.append((1, 0.0, _polish(v.ravel(), n1, s0), n1, int(n1.min())))
        out = None
        for (form, rr, ss, nn, nmin) in forms:
            pred = (nn * ss).astype(v.dtype) if form else (rr + nn * ss).astype(v.dtype)
            d = _ordi(v.ravel()) - _ordi(pred)
            cands = [(d, False)]
            rng = int(nn.max()) - nmin + 1
            if rng <= 4 * nn.size:                  # the correction is often a function of n alone: keep it per level
                tab = np.zeros(rng, np.int64)
                tab[nn - nmin] = d
                if (tab[nn - nmin] == d).all():
                    cands.insert(0, (tab, True))
            for corr, levels in cands:
                back = _unordi(_ordi(pred) + (corr[nn - nmin] if levels else corr), v.dtype)
                if not np.array_equal(back.view(np.uint8), v.ravel().view(np.uint8)):
                    continue                        # the rule does not rebuild the input: not a rule
                cost = (int(np.abs(corr).max()).bit_length() + 1) * corr.size
                if out is None or cost < out[0]:
                    out = (cost, {"ref": rr, "step": ss, "form": form, "nmin": nmin, "n": nn, "corr": corr, "levels": levels})
        if out is not None:
            return out[1]
    return None


def detect(a, noise=NOISE, max_bits=MAX_BITS):
    """-> dict(ref, step, form, nmin, n, corr, levels) for the rule behind `a`, or None (see detect_py for the fields).

    In C when the library is built, in numpy otherwise; either way the rule rebuilds every value of `a` bit for bit."""
    v = np.ascontiguousarray(a)
    if v.dtype not in (np.float32, np.float64) or v.size < 16:
        return None
    if _fdlr.available():
        return _fdlr.detect(v, _noise(v, noise), max_bits)
    return detect_py(v, noise, max_bits)


_GRID_M = (1, 2, 4, 5, 10, 20, 40, 100, 200, 1000, 2000, 10000, 20000, 100000, 200000, 1000000, 10000000, 100000000, 1000000000)


def grid_py(a):
    """the numpy reference of `grid`"""
    v = np.ascontiguousarray(a).ravel()
    x = v.astype(np.float64)
    if not v.size or not np.isfinite(x).all():
        return None
    for M in _GRID_M:
        n = np.rint(x * M)
        if np.abs(n).max() >= (2 ** 52 if v.dtype == np.float64 else 2 ** 22):   # the grid must be coarser than the float itself
            break
        n = n.astype(np.int64)                 # judged on the whole number: -0.0 rounds to 0 and is not on the grid
        if np.array_equal((n / M).astype(v.dtype).view(np.uint8), v.view(np.uint8)):
            base = int(n.min())
            n = n - base
            g = int(np.gcd.reduce(n[n != 0])) if (n != 0).any() else 1
            return n // g, M, g, base
    return None


def grid(a):
    """-> (m, M, g, base) with a == dtype((base + m * g) / M) bit for bit for a decimal M (1 .. 1e9, times 1, 2 or 4)
    and whole m >= 0, or None. A decimal grid needs no correction at all, which the step search cannot promise:
    fl(n * 0.01) is not fl(n / 100). base is the smallest whole number and g the common divisor of the rest: memory in
    4096-byte pages gives g = 4096; a decimal field with a decimal offset (-38.4 + k * 0.00119) gives M = 100000, g = 119."""
    v = np.ascontiguousarray(a)
    if v.dtype not in (np.float32, np.float64):
        return None
    return _fdlr.grid(v) if _fdlr.available() else grid_py(v)


def _grid_apply(n, M, g, base, dtype):
    if _fdlr.available():
        return _fdlr.grid_apply(n, M, g, base, dtype)
    return ((base + n.astype(np.int64) * g).astype(np.float64) / M).astype(dtype)


def _apply(n, ref, step, form, dtype, corr, levels, nmin):
    """the floats back from the whole numbers"""
    if _fdlr.available():
        return _fdlr.apply(n, ref, step, form, dtype, corr, levels, nmin)
    pred = (n.astype(np.float64) * step).astype(dtype) if form else (ref + n.astype(np.float64) * step).astype(dtype)
    if levels:
        k = n - nmin
        if k.size and (int(k.min()) < 0 or int(k.max()) >= corr.size):
            raise ValueError("rule stream: a whole number points outside the correction table")
        corr = corr[k]
    return _unordi(_ordi(pred) + corr, dtype)


MAX_DICT = 4                                   # ranks are tried while the distinct values are at most 1 / MAX_DICT of all
MAX_EXC = 0.03                                 # values off the grid are listed as exceptions while they are at most this share


def rank_py(a, maxdict):
    """the numpy reference of `ranks`"""
    v = np.ascontiguousarray(a).ravel()
    o = _ordi(v)
    u, inv = np.unique(o, return_inverse=True)
    if u.size > maxdict:
        return None
    return inv.astype(np.uint32), _unordi(u, v.dtype)


def ranks(a, maxdict=None):
    """-> (r, d): a.ravel() == d[r] bit for bit, d the distinct values of `a` in order, or None when there are more
    than `maxdict` of them (default: a quarter of the values).

    A field that holds few distinct values is coded better as ranks than as the whole numbers of its rule: levels that
    never occur take no room, so neighbours differ by less (four real ERA5 surface fields: 0.2 to 11.7 % smaller than
    the rule). Image coding knows this as histogram packing. It works on bit patterns: nan, infinities and -0.0 are
    values like any other, and no rule has to exist."""
    v = np.ascontiguousarray(a)
    if v.dtype not in (np.float32, np.float64) or not v.size:
        return None
    md = v.size // MAX_DICT if maxdict is None else int(maxdict)
    if md < 1:
        return None
    return _fdlr.rank(v, md) if _fdlr.available() else rank_py(v, md)


def _unrank(rk, dic):
    if _fdlr.available():
        return _fdlr.unrank(rk, dic)
    if rk.size and (int(rk.min()) < 0 or int(rk.max()) >= dic.size):
        raise ValueError("rule stream: a rank points outside the dictionary")
    return dic[rk]


def median_residual(n2):
    """whole numbers on a 2-D grid -> their residuals under the median predictor (LOCO-I): left / above / left + above -
    above-left, whichever is the median. First row: the value to the left; first column: the value above. Every
    prediction uses values a decoder already has (the study's first version wrapped longitude and was not decodable)."""
    a = np.ascontiguousarray(n2, np.int64)
    if a.ndim != 2:
        raise ValueError("median_residual takes a 2-D array")
    if _fdlr.available():
        return _fdlr.med_fwd(a)
    r = np.empty_like(a)
    if a.size:
        r[0, 0] = a[0, 0]; r[0, 1:] = a[0, 1:] - a[0, :-1]; r[1:, 0] = a[1:, 0] - a[:-1, 0]
        L, U, C = a[1:, :-1], a[:-1, 1:], a[:-1, :-1]
        r[1:, 1:] = a[1:, 1:] - np.where(C >= np.maximum(L, U), np.minimum(L, U), np.where(C <= np.minimum(L, U), np.maximum(L, U), L + U - C))
    return r


def median_restore(r2):
    """the inverse of median_residual"""
    r = np.ascontiguousarray(r2, np.int64)
    if r.ndim != 2:
        raise ValueError("median_restore takes a 2-D array")
    if _fdlr.available():
        return _fdlr.med_inv(r)
    a = np.empty_like(r)
    if r.size:
        a[0] = np.cumsum(r[0])
        for i in range(1, a.shape[0]):
            up = a[i - 1]; row = a[i]; row[0] = r[i, 0] + up[0]
            for j in range(1, a.shape[1]):
                L, U, C = int(row[j - 1]), int(up[j]), int(up[j - 1])
                row[j] = r[i, j] + (min(L, U) if C >= max(L, U) else max(L, U) if C <= min(L, U) else L + U - C)
    return a


def _ints(a):
    """an integer stream through the codec's own 16- or 32-bit path (the bit patterns, exactly as the checkpoints do)"""
    lo, hi = int(a.min(initial=0)), int(a.max(initial=0))
    if -32768 <= lo and hi <= 32767:
        return 16, a.astype(np.int16)
    if -2147483648 <= lo and hi <= 2147483647:
        return 32, a.astype(np.int32)
    return 64, a.astype(np.int64)


def _zig(a):
    """signed -> unsigned, small values first. In uint64: an ordinary int64 shift overflows for anything above 2^62,
    and a zigzag that comes out negative made the width below look like one bit, which packed the stream away. The
    packer is verified before it is used (_code) because that defect was silent."""
    v = np.ascontiguousarray(a, np.int64)
    return (v.astype(np.uint64) << np.uint64(1)) ^ (v >> np.int64(63)).astype(np.uint64)


def _unzig(z):
    z = np.ascontiguousarray(z, np.uint64)
    return (z >> np.uint64(1)).astype(np.int64) ^ -((z & np.uint64(1)).astype(np.int64))


def _pack(z, bits):
    """whole numbers 0..2^bits-1 packed into exactly `bits` bits each, in chunks so nothing large is held"""
    sh = np.arange(bits - 1, -1, -1, dtype=np.uint64)
    out = []
    step = 1 << 20
    for i in range(0, z.size, step):
        c = np.ascontiguousarray(z[i:i + step], np.uint64)
        m = ((c[:, None] >> sh[None, :]) & np.uint64(1)).astype(np.uint8)
        out.append(np.packbits(m.ravel()).tobytes())
    return b"".join(out)


def _unpack(blob, n, bits):
    z = np.empty(n, np.uint64)
    sh = np.arange(bits - 1, -1, -1, dtype=np.uint64)
    step = 1 << 20
    p = 0
    for i in range(0, n, step):
        m = min(step, n - i)
        nb = (m * bits + 7) // 8
        if p + nb > len(blob):
            raise ValueError("rule stream: the packed whole numbers are shorter than the array")
        b = np.unpackbits(np.frombuffer(blob, np.uint8, nb, p))[:m * bits].reshape(m, bits).astype(np.uint64)
        z[i:i + m] = (b << sh[None, :]).sum(axis=1, dtype=np.uint64)
        p += nb
    return z


BLK = 256


def _pack_blk(z, blk=BLK):
    """every block of `blk` values packed at its OWN width: one byte of width a block, then that block's bits.

    A gridded field recovered to whole numbers is smooth, so its differences are small nearly everywhere and large in
    a few places (a coastline, a storm). One width for the whole stream pays the worst case everywhere: measured on
    real ERA5 sea-level pressure, 17.0 bits a value where the archive itself spends 16.7. Per block the overhead is
    0.03 bits a value and the worst case is paid only where it happens."""
    nb = -(-z.size // blk)
    w = np.zeros(nb, np.uint8)
    pay = []
    for i in range(nb):
        c = z[i * blk:(i + 1) * blk]
        bits = max(1, int(c.max(initial=0)).bit_length())
        w[i] = bits
        pay.append(_pack(c, bits))
    return w.tobytes() + b"".join(pay)


def _unpack_blk(blob, n, blk=BLK):
    nb = -(-n // blk)
    if len(blob) < nb:
        raise ValueError("rule stream: the block widths are missing")
    w = np.frombuffer(blob, np.uint8, nb)
    z = np.empty(n, np.uint64)
    p = nb
    for i in range(nb):
        m = min(blk, n - i * blk)
        bits = int(w[i])
        if not 1 <= bits <= 64:
            raise ValueError("rule stream: block width %d" % bits)
        nby = (m * bits + 7) // 8
        if p + nby > len(blob):
            raise ValueError("rule stream: a packed block runs past the end")
        z[i * blk:i * blk + m] = _unpack(blob[p:p + nby], m, bits)
        p += nby
    return z


def _code(a, level, threads, stride=0, effort=1):
    """an integer stream, whichever is smallest: the codec's own 16/32-bit path on the words (as the checkpoints do),
    the values zigzagged and packed at one width, or packed at a width per block of 256, OR the integer coder itself
    (stream code 201, `mlcodec.ints`, `src_c/fdli.c`, own predictors / tokens / contexts; on a correction stream of
    zeros and +-1 it spends about 1 bit a value, not 3.7), OR bit packing; the shortest is kept. Bit packing is the
    cheap floor, and this is what keeps this front end ahead of xz."""
    # With the integer coder built, a stream of more than 4096 values goes to it alone. Measured on the catalogue, the
    # weather fields and the monitoring table: it was the shortest candidate for every such stream, and building the
    # others (bit packing in numpy above all) took 15-25 times its time. Short streams still try everything: there
    # the coder's header can lose to plain packing, and everything is cheap.
    if ints.available() and a.size and (effort < 1 or a.size > 4096):
        lo, hi = int(a.min()), int(a.max())
        nd = np.int32 if -2147483648 <= lo and hi <= 2147483647 else np.int64
        return 201, bytes([4 if nd is np.int32 else 8]) + ints.encode(a.astype(nd), stride=stride, threads=threads, copy=effort >= 2)
    w, s = _ints(a)
    if w == 16:
        cand = [(16, compress(s.view(np.float16), level=level, threads=threads))]
    elif w == 32:
        cand = [(32, compress(s.view(np.float32), level=level, threads=threads))]
    else:
        cand = [(64, compress(s.view(np.float32), level=level, threads=threads))]
    z = _zig(a)
    bits = max(1, int(z.max(initial=0)).bit_length()) if a.size else 1
    exp = np.ascontiguousarray(a, np.int64)
    if bits < w:                                    # one width for the stream
        blob = _pack(z, bits)
        if np.array_equal(_unzig(_unpack(blob, a.size, bits)), exp):
            cand.append((128 + bits, blob))
    if a.size > BLK:                                # a width per block
        blob = _pack_blk(z)
        if np.array_equal(_unzig(_unpack_blk(blob, a.size)), exp):
            cand.append((200, blob))
    if ints.available() and a.size:                 # the integer coder: its own predictors, tokens and contexts
        lo, hi = int(a.min()), int(a.max())
        nd = np.int32 if -2147483648 <= lo and hi <= 2147483647 else np.int64
        cand.append((201, bytes([4 if nd is np.int32 else 8]) + ints.encode(a.astype(nd), stride=stride, threads=threads)))
    return min(cand, key=lambda c: len(c[1]))


def _uncode(w, blob, n, threads):
    if w == 201:
        if not blob or blob[0] not in (4, 8): raise ValueError("rule stream: bad integer width")
        return ints.decode(blob[1:], np.int32 if blob[0] == 4 else np.int64, (n,), threads).astype(np.int64)
    if w == 200:
        return _unzig(_unpack_blk(blob, n))                       # a width per block of 256
    if w >= 128:
        return _unzig(_unpack(blob, n, w - 128))                  # one width, 1..64, so w is 129..192
    if w == 16:
        return np.asarray(decompress(blob, "float16", (n,), threads=threads)).view(np.int16).astype(np.int64)
    if w == 32:
        return np.asarray(decompress(blob, "float32", (n,), threads=threads)).view(np.int32).astype(np.int64)
    return np.asarray(decompress(blob, "float32", (2 * n,), threads=threads)).view(np.int64)


BLOCK_MIN = 1024


def _whole_dec(w, kind, blob, size, shape, threads):
    """the whole numbers back from their stream: as they are (0), from differences (1), or from block minima (2)"""
    if kind == 2:
        if len(blob) < 13:
            raise ValueError("rule stream: truncated")
        blk, mw, mln = struct.unpack("<IBQ", blob[:13])
        if blk < 1 or 13 + mln > len(blob):
            raise ValueError("rule stream: damaged block minima")
        lo = np.cumsum(_uncode(mw, bytes(blob[13:13 + mln]), -(-size // blk), threads))
        r = _uncode(w, bytes(blob[13 + mln:]), size, threads)
        if _fdlr.available():
            return _fdlr.addblk(np.require(r, np.int64, ["C", "W"]), lo, blk)
        return r + np.repeat(lo, blk)[:size]
    if kind not in (0, 1):
        raise ValueError("rule stream: unknown predictor %d" % kind)
    return _unpredict(_uncode(w, blob, size, threads), shape, kind)


def _predict(n, shape, kind):
    """0: the whole numbers as they are. 1: the difference to the previous one.

    Only these two are applied here. The study's ERA5 numbers used a 2-D median predictor (LOCO-I) on the recovered
    field (4.66-8.85 bits a value); through stream code 201 with a row length (`stride`), `fdli`'s row predictors,
    including LOCO-I, apply to the whole numbers in C (`src_c/fdli.c`); `_code` passes `stride` for kind 0."""
    if kind == 1:
        return np.diff(n, prepend=n[:1] * 0)
    return n


def _unpredict(r, shape, kind):
    if kind == 1:
        return np.cumsum(r)
    return r


def encode(a, level=1, threads=None, noise=NOISE, effort=1, forms=("grid", "rule", "ranks", "exceptions")):
    """float32 / float64 -> bytes. The rule, the whole numbers and the rounding correction. Exact, or a plain
    fallback (the values coded as they are) when no rule holds.

    effort 1 (default): the whole numbers are coded twice, as they are and as differences to the previous value, and
    the shorter is kept.
    effort 0: coded once, as they are: about twice as fast to write, a little larger (the catalogue: +0.8 %; a weather
    field: the same bytes).
    effort 2: as 1, and the integer coder also searches each stream for repeated runs (several times slower to write).
    Either way a stream of up to 4096 values also tries the codec's 16/32-bit path and plain bit packing.
    forms: which descriptions may be used ("grid", "rule", "ranks", "exceptions"); the default tries all and keeps the
    shortest (at effort 0: picks one before coding). "exceptions" lets a grid or rule hold for all values but a few
    listed ones (nan, infinities, up to 3 % of values off the grid). Data that fits none is coded as it is."""
    shape = np.shape(a)                            # before ascontiguousarray, which turns a 0-d array into shape (1,)
    v = np.ascontiguousarray(a).reshape(shape if shape else (1,))
    if str(v.dtype) not in _DT:
        raise TypeError("mlcodec.rules handles float32 and float64; got %s" % v.dtype)
    head = MAGIC + struct.pack("<BBB", VERSION, _DT[str(v.dtype)], len(shape)) + b"".join(struct.pack("<Q", s) for s in shape)
    tail = struct.pack("<I", ints.crc32(v))   # of the original bytes: any damaged part shows on decode
    if v.size == 0:
        return head + struct.pack("<BBB", 0, 0, 0) + struct.pack("<Q", 0) + tail
    row = shape[-1] if len(shape) >= 2 else 0   # a grid: the integer coder predicts from the row above as well

    def whole(n):
        best = None
        for kind in ((0, 1) if effort >= 1 else (0,)):
            w, blob = _code(_predict(n, shape, kind), level, threads, row if kind == 0 else 0, effort)
            if best is None or len(blob) < len(best[2]):
                best = (kind, w, blob)
        if effort >= 1 and not row and n.size >= 4 * BLOCK_MIN:
            # kind 2: every value against the lowest of its block of 1024. A catalogue sorted in zones of declination
            # holds values that are uniform inside a zone and far apart between zones; neither the values nor their
            # differences show that, the block minimum does (sao declination: 22.49 -> 21.8 bits a record).
            lo = np.minimum.reduceat(n, np.arange(0, n.size, BLOCK_MIN))
            mw, mblob = _code(np.diff(lo, prepend=np.zeros(1, np.int64)), level, threads, 0, effort)
            w, blob = _code(n - np.repeat(lo, BLOCK_MIN)[:n.size], level, threads, 0, effort)
            blob = struct.pack("<IBQ", BLOCK_MIN, mw, len(mblob)) + mblob + blob
            if len(blob) < len(best[2]):
                best = (2, w, blob)
        return best

    def as_ranks():                                # body 3: ranks in the value-ordered dictionary of the distinct values
        rd = ranks(v) if "ranks" in forms else None
        if rd is None:
            return None
        kind, w, blob = whole(rd[0].astype(np.int64))
        dw, dblob = _code(np.diff(_ordi(rd[1]), prepend=np.zeros(1, np.int64)), level, threads, 0, effort)
        return head + struct.pack("<BBB", 3, w, kind) + struct.pack("<QBQQ", rd[1].size, dw, len(dblob), len(blob)) + dblob + blob + tail

    def find():                                    # ("grid", n, M, g), ("rule", n, r) or None
        gr = grid(v) if "grid" in forms else None
        if gr is not None:
            return ("grid",) + gr
        r = detect(v, noise=noise) if "rule" in forms else None
        return None if r is None else ("rule", r["n"], r)

    def as_rule(f):                                # body 2 (decimal grid) or 1 (offset or plain rule)
        kind, w, blob = whole(f[1])
        if f[0] == "grid":
            return head + struct.pack("<BBB", 2, w, kind) + struct.pack("<qqqQ", f[2], f[3], f[4], len(blob)) + blob + tail
        r = f[2]
        corr = r["corr"]
        cw, cblob = _code(corr, level, threads, 0, effort)
        cdiff = 0
        if r["levels"] and effort >= 1:            # a table indexed by n is a staircase: its difference is zero almost everywhere
            dw, dblob = _code(np.diff(corr, prepend=np.zeros(1, np.int64)), level, threads, 0, effort)
            if len(dblob) < len(cblob): cw, cblob, cdiff = dw, dblob, 1
        flags = (1 if r["levels"] else 0) | (2 * cdiff) | (4 if r["form"] else 0)
        return (head + struct.pack("<BBB", 1, w, kind) + struct.pack("<ddQBQQ", r["ref"], r["step"], len(blob), cw, len(cblob), r["corr"].size)
                + bytes([flags]) + struct.pack("<q", r["nmin"]) + blob + cblob + tail)

    if effort < 1 and v.size >= 4096 and "ranks" in forms:
        # one pass only: ranks whenever the distinct values are few enough. On 720 real ERA5 fields ranks were the
        # shorter form on 596 and within 1 % of the rule on the rest, and they need no search for a step.
        out = as_ranks()
        if out is not None:
            return out
    f = find()
    flat = v.ravel()
    def plain():                                   # body 0: the floats as ordered whole numbers
        w, blob = _code(_ordi(flat), level, threads, 0, effort)
        return head + struct.pack("<BBB", 0, w, 0) + struct.pack("<Q", len(blob)) + blob + tail

    def with_exceptions():
        """body 4: the values that fit no description of the rest (nan, infinities, values off the grid) are listed -
        their positions and their bits - and the array with each of them replaced by the regular value before it is
        coded as a stream of its own. A monitoring column that is a whole number over 900 except for a few gaps and
        strays is recovered this way; without it one nan costs the column its rule."""
        if "rule" not in forms or flat.size < 64:
            return None
        bad = ~np.isfinite(flat)
        if bad.all():
            return None
        fill = _fill(flat, bad) if bad.any() else flat
        strays = None
        r0 = detect(fill, noise=noise) if grid(fill) is None else True
        if _fdlr.available() and (r0 is None or (r0 is not True and not _worth(r0, v.dtype.itemsize))):
            strays = _fdlr.outliers(fill, _noise(fill, noise), MAX_EXC)
            if strays is not None:
                bad = bad | strays
                fill = _fill(flat, bad)
        k = int(bad.sum())
        if k == 0 or k > MAX_EXC * flat.size + 16 and strays is None and effort < 1:
            return None
        inner = encode(fill.reshape(v.shape), level, threads, noise, effort, tuple(x for x in forms if x != "exceptions"))
        if inner[len(head)] not in (1, 2):         # the rest has no rule either: nothing gained
            return None
        idx = np.flatnonzero(bad)
        pw, pblob = _code(np.diff(idx, prepend=0), level, threads, 0, effort)
        rw, rblob = _code(_ordi(flat[idx]), level, threads, 0, effort)
        return head + struct.pack("<BBB", 4, pw, rw) + struct.pack("<QQQ", k, len(pblob), len(rblob)) + pblob + rblob + inner[len(head):-4] + tail

    out = None
    if f is not None and f[0] == "rule" and not _worth(f[2], v.dtype.itemsize):
        f = None
    if f is None and "exceptions" in forms:
        out = with_exceptions()
    if out is not None and effort < 1:
        return out
    if out is None and f is not None and effort < 1:
        return as_rule(f)
    cands = [out, as_rule(f) if f is not None else None, as_ranks() if v.size >= 4096 or f is None else None]
    if f is None or out is not None:
        cands.append(plain())                      # nothing found, or found only with exceptions: the plain form competes
    cands = [c for c in cands if c is not None]
    return min(cands, key=len) if cands else plain()


def _worth(r, itemsize):
    """False for a "rule" whose whole numbers plus corrections are as wide as the float itself (three quarters of its
    bits or more): a fit through data that is on no grid, with corrections of a billion float steps"""
    n = r["n"]
    return int(np.abs(r["corr"]).max()).bit_length() + int(n.max() - n.min()).bit_length() <= 6 * itemsize


def _fill(flat, bad):
    """`flat` with every flagged value replaced by the unflagged value before it (the first unflagged one for a leading run)"""
    good = np.flatnonzero(~bad)
    src = good[np.clip(np.searchsorted(good, np.arange(flat.size), side="right") - 1, 0, None)]
    return np.ascontiguousarray(flat[src])


def decode(blob, threads=None):
    """bytes from encode() or encode_each() -> the original array, bit for bit. A stream of version 3 or later is
    checked against the CRC-32 of the original bytes it ends with: a damaged stream raises ValueError instead of
    returning other values."""
    return _decode(blob, threads, True)


def _decode(blob, threads, check, into=None):
    # the check is skipped only when the caller checks the bytes it builds from the result (record streams).
    # into = (dtype, rec, recsize, offset, nrec): a record stream's field; where the body allows it the values are written
    # straight into the records and None is returned, otherwise the array (which the caller writes in)
    b = memoryview(blob)
    if len(b) >= 8 and bytes(b[:8]) == SET_MAGIC:
        return decode_each(blob, threads)
    if len(b) < 11 or bytes(b[:8]) != MAGIC:
        raise ValueError("not an mlcodec rule stream")
    ver = b[8]
    if not 1 <= ver <= VERSION:
        raise ValueError("rule stream version %d: this build reads versions 1 to %d" % (ver, VERSION))
    if ver < 3:
        return _decode_body(b, threads)
    if len(b) < 15:
        raise ValueError("rule stream: truncated")
    try:
        out = _decode_body(b[:-4], threads, None if check else into)
    except ValueError:
        raise
    except Exception as e:                         # a damaged length or code makes numpy / struct fail in many ways
        raise ValueError("rule stream: damaged data (%s)" % type(e).__name__)
    if out is None:
        return None
    if check and ints.crc32(out) != struct.unpack("<I", bytes(b[-4:]))[0]:
        raise ValueError("rule stream: checksum mismatch of the decoded values")
    return out


def _into(into, dtype, shape):
    """the record field `into` when this body may be written straight into it (same dtype, one value a record)"""
    if into is None or not _fdlr.available() or np.dtype(dtype) != into[0]:
        return None
    if shape != (into[4],):
        raise ValueError("record stream: a float field of another shape")
    return into


def _decode_body(b, threads=None, into=None):
    ver, dt, nd = struct.unpack("<BBB", b[8:11])
    if dt not in _DTN:
        raise ValueError("rule stream: unknown dtype code %d" % dt)
    if nd > 32 or len(b) < 11 + 8 * nd + 3:
        raise ValueError("rule stream: truncated")
    p = 11
    shape = tuple(struct.unpack("<Q", b[p + 8 * i:p + 8 * i + 8])[0] for i in range(nd))
    p += 8 * nd
    dtype = _DTN[dt]
    size = 1
    for d in shape:                                # the product of no dimensions is 1: a 0-d array holds one value
        size *= d
    if size > 1 << 40:
        raise ValueError("rule stream: damaged shape")
    has, w, kind = struct.unpack("<BBB", b[p:p + 3])
    p += 3
    if has == 0:
        ln, = struct.unpack("<Q", b[p:p + 8])
        p += 8
        if size == 0:
            return np.zeros(shape, dtype)
        if p + ln != len(b):
            raise ValueError("rule stream: truncated or with trailing bytes")
        o = _uncode(w, bytes(b[p:p + ln]), size, threads)
        return _unordi(o, dtype).reshape(shape)
    if has == 2 and ver >= 4:                      # the decimal grid
        M, g, base, ln = struct.unpack("<qqqQ", b[p:p + 32])
        p += 32
        if M < 1 or g < 1 or p + ln != len(b):
            raise ValueError("rule stream: damaged grid")
        n = _whole_dec(w, kind, bytes(b[p:p + ln]), size, shape, threads)
        return _grid_apply(n, M, g, base, dtype).reshape(shape)
    if has == 4 and ver >= 4:                      # exceptions, then the body of the array without them
        k, pln, rln = struct.unpack("<QQQ", b[p:p + 24])
        p += 24
        if k < 1 or k > size or p + pln + rln + 3 > len(b) or b[p + pln + rln] not in (1, 2):
            raise ValueError("rule stream: damaged exception list")
        idx = np.cumsum(_uncode(w, bytes(b[p:p + pln]), k, threads))
        raw = _unordi(_uncode(kind, bytes(b[p + pln:p + pln + rln]), k, threads), dtype)
        if int(idx.min()) < 0 or int(idx.max()) >= size:
            raise ValueError("rule stream: an exception points outside the array")
        out = _decode_body(bytes(b[:11 + 8 * nd]) + bytes(b[p + pln + rln:]), threads).reshape(-1).copy()
        out[idx] = raw
        return out.reshape(shape)
    if has == 3 and ver >= 4:                      # ranks in a value-ordered dictionary
        nd_, dw, dln, ln = struct.unpack("<QBQQ", b[p:p + 25])
        p += 25
        if nd_ < 1 or nd_ > size or p + dln + ln != len(b):
            raise ValueError("rule stream: damaged dictionary")
        dic = _unordi(np.cumsum(_uncode(dw, bytes(b[p:p + dln]), nd_, threads)), dtype)
        rk = _whole_dec(w, kind, bytes(b[p + dln:p + dln + ln]), size, shape, threads)
        f = _into(into, dtype, shape)
        if f is not None:                          # each value straight into its record: no column, no join pass
            dic = np.ascontiguousarray(dic)
            _fdlr.lookup_into(rk, dic.view(np.uint8).reshape(-1, dic.itemsize), f[1], f[2], f[3])
            return None
        return _unrank(rk, np.ascontiguousarray(dic)).reshape(shape)
    if has != 1:
        raise ValueError("rule stream: unknown body code %d" % has)
    ref, step, ln, cw, cln, csize = struct.unpack("<ddQBQQ", b[p:p + 8 + 8 + 8 + 1 + 8 + 8])
    p += 8 + 8 + 8 + 1 + 8 + 8
    flags = b[p]
    levels, cdiff, form = bool(flags & 1), bool(flags & 2), (flags >> 2) & 1
    if flags & ~(7 if ver >= 4 else 3): raise ValueError("rule stream: unknown flags %d" % flags)
    p += 1
    nmin = 0
    if ver >= 4:
        nmin, = struct.unpack("<q", b[p:p + 8])
        p += 8
    if p + ln + cln != len(b) or csize > 4 * size + 16 or (not levels and csize != size):
        raise ValueError("rule stream: truncated or with trailing bytes")
    n = _whole_dec(w, kind, bytes(b[p:p + ln]), size, shape, threads) if ver >= 4 else _unpredict(_uncode(w, bytes(b[p:p + ln]), size, threads), shape, kind)
    p += ln
    corr = _uncode(cw, bytes(b[p:p + cln]), csize, threads)
    if cdiff: corr = np.cumsum(corr)
    if ver < 4:                                    # versions 1-3: the plain form was written as a zero reference
        pred = (ref + n.astype(np.float64) * step).astype(dtype)
        return _unordi(_ordi(pred) + (corr[n] if levels else corr), dtype).reshape(shape)
    f = _into(into, dtype, shape)
    if f is not None:
        _fdlr.apply_into(n, ref, step, form, dtype, corr, levels, nmin, f[1], f[2], f[3])
        return None
    return _apply(n, ref, step, form, dtype, corr, levels, nmin).reshape(shape)


def encode_each(a, level=1, threads=None, noise=NOISE, effort=1, forms=("grid", "rule", "ranks", "exceptions")):
    """every slice a[i] along the first axis coded with its own rule, on parallel threads -> bytes for decode().

    A weather archive holds one field per hour and level, each with its own reference and step; one rule over the
    whole array does not exist. This is the form to use for such data, and the form whose speed is quoted."""
    shape = np.shape(a)
    v = np.ascontiguousarray(a)
    if str(v.dtype) not in _DT:
        raise TypeError("mlcodec.rules handles float32 and float64; got %s" % v.dtype)
    if len(shape) < 2:
        raise ValueError("encode_each takes an array of two or more dimensions")
    t = max(1, int(threads or os.cpu_count() or 1))
    one = lambda i: encode(v[i], level, 1, noise, effort, forms)
    if t == 1 or shape[0] < 2:
        parts = [one(i) for i in range(shape[0])]
    else:
        with ThreadPoolExecutor(min(t, shape[0])) as ex:
            parts = list(ex.map(one, range(shape[0])))
    return (SET_MAGIC + struct.pack("<BBB", 1, _DT[str(v.dtype)], len(shape)) + b"".join(struct.pack("<Q", s) for s in shape)
            + b"".join(struct.pack("<Q", len(p)) for p in parts) + b"".join(parts))


def decode_each(blob, threads=None):
    """bytes from encode_each() -> the original array, bit for bit; each slice is checked by its own CRC-32"""
    b = memoryview(blob)
    if len(b) < 11 or bytes(b[:8]) != SET_MAGIC:
        raise ValueError("not an mlcodec rule set")
    ver, dt, nd = struct.unpack("<BBB", b[8:11])
    if ver != 1 or dt not in _DTN or not 2 <= nd <= 32 or len(b) < 11 + 8 * nd:
        raise ValueError("rule set: damaged header")
    shape = struct.unpack("<%dQ" % nd, b[11:11 + 8 * nd])
    p = 11 + 8 * nd
    k = shape[0]
    if k > (len(b) - p) // 8:
        raise ValueError("rule set: truncated")
    lens = struct.unpack("<%dQ" % k, b[p:p + 8 * k])
    p += 8 * k
    if p + sum(lens) != len(b):
        raise ValueError("rule set: truncated or with trailing bytes")
    offs = [p]
    for ln in lens:
        offs.append(offs[-1] + ln)
    dtype = np.dtype(_DTN[dt])

    def one(i):
        o = decode(b[offs[i]:offs[i + 1]], 1)
        if o.shape != tuple(shape[1:]) or o.dtype != dtype:
            raise ValueError("rule set: slice %d has another shape or type" % i)
        return o
    t = max(1, int(threads or os.cpu_count() or 1))
    if k == 0:
        return np.zeros(shape, dtype)
    if t == 1 or k < 2:
        parts = [one(i) for i in range(k)]
    else:
        with ThreadPoolExecutor(min(t, k)) as ex:
            parts = list(ex.map(one, range(k)))
    out = np.empty(shape, dtype)
    for i, o in enumerate(parts):
        out[i] = o
    return out


def explain(a, noise=NOISE):
    """one line: the rule found and what it costs, or why there is none"""
    v = np.ascontiguousarray(a)
    if str(v.dtype) not in _DT:
        return "no whole-number rule: not a float32 / float64 array"
    gr = grid(v) if v.size else None
    if gr is not None:
        n, M, g, base = gr
        return ("value = (%d + n * %d) / %d exactly (a decimal grid), n in 0..%d (%d bits of %d stored); no rounding correction"
                % (base, g, M, n.max(), int(n.max()).bit_length(), 8 * v.dtype.itemsize))
    r = detect(v, noise=noise)
    if r is None:
        rd = ranks(v)
        if rd is not None:
            return "no whole-number rule; %d distinct values among %d: coded as ranks in their ordered list" % (rd[1].size, v.size)
        return "no whole-number rule: the values do not sit on one grid (or there are too few of them)"
    n = r["n"]
    bits = max(int(n.max()).bit_length(), int(-n.min()).bit_length() if n.min() < 0 else 0)
    nz = float(np.mean(r["corr"] != 0))
    form = "n * %.17g" % r["step"] if r["form"] else "%.17g + n * %.17g" % (r["ref"], r["step"])
    return ("value = %s, n in %d..%d (%d bits of %d stored); rounding correction %s, %.2f %% of them nonzero"
            % (form, n.min(), n.max(), bits, 8 * v.dtype.itemsize, "one per level" if r["levels"] else "one per value", 100 * nz))


from ._tables import (encode_table, decode_table, encode_records, decode_records, encode_calibrated, decode_calibrated, sky_image,   # noqa: E402
                      TABLE_MAGIC, RECORD_MAGIC, CAL_MAGIC)
