"""Whole numbers, losslessly: the codec's integer path (C library fdli, `src_c/fdli.c`).

    import mlcodec.ints as ints
    blob = ints.encode(a)                 # a: any integer or bool array; a 2-D+ array is coded as a grid of rows
    b = ints.decode(blob, a.dtype, a.shape)

What the coder does, per stream: one exact predictor chosen by coded cost (none, previous value, second difference,
row-and-column differences, the LOCO-I median, the value one row up), then per block of 2^18 values a token for each
residual (small values are their own token; larger ones give their bit length and the two bits after the leading one,
the rest go out as plain bits), coded with static 12-bit tables under a context taken from the neighbours' bit lengths.
Whole-number arithmetic only: the same bytes on every machine. A stream carries a checksum of the values; a damaged
stream raises ValueError, it never returns wrong numbers.

Measured (4 M values, of raw; `research/intcoder/test_fdli.log`): int64 token ids 19.6 %, int32 ids 39.2 %, uint16
ids 74.9 %, int32 indices 0..255 25.0 %, a 0/1 mask in int32 3.1 % (lzma on the same tensors 22.4 / 44.4 / 81.3 / 26.2
/ 3.7 %, measured; recorded 80.9 / 26.1). The whole numbers of ARCO-ERA5 surface fields, `fdli` directly: 8.54 / 7.60
/ 5.92 / 4.24 bits a value (median predictor + pcodec 8.82 / 7.99 / 6.23 / 5.07); through `mlcodec.rules` end to end
(8.59 / 7.61 / 5.89 / 4.28; `research/intcoder/era5_package.log`).

Large arrays are cut into pieces of 2^20 values (whole rows), coded on parallel threads; each piece is its own stream.
A piece with repeats is stored as a LITERAL / COPY parse (matches of three values or more inside the piece), its
four streams coded by the same coder, when that is smaller: real token ids fall from 9.4-11.8 to about 3.3-5.9 bits.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""
import ctypes, os, struct, zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
MAGIC = b"FDLJ"
PIECE = 1 << 20
_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    names = ["fdli.dll"] if os.name == "nt" else ["libfdli.so", "libfdli.dylib"]
    for d in (os.environ.get("FDL4_LIB_DIR", ""), os.path.join(_here, "_lib"), _here):
        for n in names:
            p = os.path.join(d, n)
            if d and os.path.exists(p):
                lib = ctypes.CDLL(p)
                lib.fdli_bound.restype = ctypes.c_size_t; lib.fdli_bound.argtypes = [ctypes.c_size_t, ctypes.c_int]
                if hasattr(lib, "fdli_init"): lib.fdli_init.restype = None; lib.fdli_init()   # tables filled once, before any thread
                lib.fdli_encode.restype = ctypes.c_size_t
                lib.fdli_encode.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
                lib.fdli_decode.restype = ctypes.c_int
                lib.fdli_decode.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                lib.fdli_lz_parse.restype = ctypes.c_size_t
                lib.fdli_lz_parse.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int] + [ctypes.c_void_p] * 4 + [ctypes.POINTER(ctypes.c_size_t)]
                lib.fdli_lz_parse_opt.restype = ctypes.c_size_t
                lib.fdli_lz_parse_opt.argtypes = lib.fdli_lz_parse.argtypes
                lib.fdli_lz_expand.restype = ctypes.c_int
                lib.fdli_lz_expand.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                if hasattr(lib, "fdli_crc32"):
                    lib.fdli_crc32.restype = ctypes.c_uint32; lib.fdli_crc32.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
                if hasattr(lib, "fdli_unrank"):
                    lib.fdli_unrank.restype = ctypes.c_int
                    lib.fdli_unrank.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int]
                if hasattr(lib, "fdli_lz_parse_opt2"):
                    lib.fdli_lz_parse_opt2.restype = ctypes.c_size_t; lib.fdli_lz_parse_opt2.argtypes = lib.fdli_lz_parse.argtypes
                    lib.fdli_lz_parse_opt2d.restype = ctypes.c_size_t; lib.fdli_lz_parse_opt2d.argtypes = lib.fdli_lz_parse.argtypes + [ctypes.c_int, ctypes.c_int]
                    lib.fdli_lz_expand2.restype = ctypes.c_int; lib.fdli_lz_expand2.argtypes = lib.fdli_lz_expand.argtypes
                _lib = lib
                return lib
    raise OSError("mlcodec: the fdli library was not found next to the package; reinstall, or build it with build_lib.py")


def crc32(data, value=0):
    """zlib.crc32(data, value) of the bytes of data (bytes, bytearray, memoryview or a numpy array, read without a copy),
    with the CPU's carry-less multiply or CRC instructions where it has them (fdli_crc32): the same value, about 3x
    faster than zlib (7.25 MB: 0.51 ms against 1.63 ms, AMD EPYC 9V74)"""
    a = np.ascontiguousarray(data).reshape(-1).view(np.uint8) if isinstance(data, np.ndarray) else np.frombuffer(data, np.uint8)
    try:
        lib = _load()
    except OSError:
        lib = None
    if lib is None or not hasattr(lib, "fdli_crc32"):
        return zlib.crc32(a, value) & 0xFFFFFFFF
    return int(lib.fdli_crc32(a.ctypes.data, a.nbytes, value & 0xFFFFFFFF))


def available():
    try:
        _load(); return True
    except OSError:
        return False


def _threads(threads):
    return max(1, int(threads or os.cpu_count() or 1))


_POOLS = {}
_POOL_LOCK = __import__("threading").Lock()


def _map(f, items, threads):
    """f over items on at most `threads` threads of a pool kept for the process (no pool is built per call);
    one thread, or one item: in the caller. A call from inside a pool thread also runs in the caller (no deadlock)."""
    items = list(items); t = min(_threads(threads), len(items))
    if t <= 1 or __import__("threading").current_thread().name.startswith("mlcodec-ints"):
        return [f(x) for x in items]
    with _POOL_LOCK:
        ex = _POOLS.get(t)
        if ex is None:
            ex = _POOLS[t] = ThreadPoolExecutor(t, thread_name_prefix="mlcodec-ints")
    return list(ex.map(f, items))


def _one(a, signed, stride):
    lib = _load(); w = a.dtype.itemsize; cap = lib.fdli_bound(a.size, w); out = np.empty(cap, np.uint8)
    n = lib.fdli_encode(a.ctypes.data, a.size, w, signed, stride, out.ctypes.data, cap)
    if not n:
        raise MemoryError("mlcodec.ints: encoding %d values failed" % a.size)
    return out[:n].tobytes()


LZ = b"FDLZ"                                     # a piece in copy mode: literals + three streams describing the matches
LZ2 = b"FDLY"                                    # copy mode 2 (written since 2026-12-03): short copies at the four last distances
RK = b"FDLR"                                     # a piece as frequency ranks + its dictionary
PIECE_COPY = 1 << 22                             # pieces of an array with repeats: a longer window


def _rank(a, signed, plain_len):
    """the piece as ranks by frequency, or None when that cannot pay (frequency already follows magnitude)"""
    n = a.size
    if n < 4096:
        return None
    s = a[::max(1, n // 65536)][:65536]; _, c = np.unique(s, return_counts=True)
    if c.size > 0.7 * s.size or 8.0 * plain_len / n - float(-(c * np.log2(c / s.size)).sum()) / s.size < 0.15:   # 1.0 until 2026-12-03 (sao: 0.23 bit left)
        return None
    vals, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    order = np.lexsort((vals, -cnt.astype(np.int64))); rank_of = np.empty(vals.size, np.uint32); rank_of[order] = np.arange(vals.size, dtype=np.uint32)
    parts = [_one(np.ascontiguousarray(vals), signed, 0), _one(cnt.astype(np.uint32), 0, 0), _one(np.ascontiguousarray(rank_of[inv.reshape(-1)]), 0, 0)]
    return RK + struct.pack("<IIIII", vals.size, crc32(a), *map(len, parts)) + b"".join(parts)


def _plain(a, signed, stride):
    """the smaller of the coder as it is and the rank form"""
    b = _one(a, signed, stride); r = _rank(a, signed, len(b))
    return r if r is not None and len(r) < len(b) else b


def _unrank(src, off, ln, out):
    lib = _load()
    if ln < 24:
        return -1
    nv, crc, l0, l1, l2 = struct.unpack("<IIIII", bytes(src[off + 4:off + 24]))
    if 24 + l0 + l1 + l2 != ln or nv > out.size or nv == 0:
        return -1
    vals = np.empty(nv, out.dtype); cnt = np.empty(nv, np.uint32); rk = np.empty(out.size, np.uint32); p = off + 24
    for arr, l in ((vals, l0), (cnt, l1), (rk, l2)):
        rc = lib.fdli_decode(src.ctypes.data + p, l, arr.ctypes.data, arr.size, arr.dtype.itemsize); p += l
        if rc:
            return rc
    if hasattr(lib, "fdli_unrank"):                  # table by a radix sort and the look-up in C: no sort and no take in Python
        return lib.fdli_unrank(vals.ctypes.data, cnt.ctypes.data, nv, rk.ctypes.data, rk.size, out.ctypes.data, out.dtype.itemsize)
    if rk.max(initial=0) >= nv:
        return -1
    np.take(vals[np.lexsort((vals, -cnt.astype(np.int64)))], rk, out=out)
    return 0                                 # the three streams were each checked by fdli_decode; crc is kept in the format only


def _part_decode(src, off, ln, out, par=False):
    """one stored stream of any kind -> out (in place); 0 or a decoder code. par: this is the only piece being decoded,
    so a copy piece may put its four streams on threads of its own"""
    kind = bytes(src[off:off + 4]) if ln >= 4 else b""
    if kind in (LZ, LZ2):
        return _uncopy(src, off, ln, out, par)
    if kind == RK:
        return _unrank(src, off, ln, out)
    return _load().fdli_decode(src.ctypes.data + off, ln, out.ctypes.data, out.size, out.dtype.itemsize)


DEPTHS = {True: (256, 128), 256: (256, 128), 1024: (1024, 256), 4096: (4096, 512)}   # copy= -> candidates a position, whole-copy length


def _copy(a, signed, copy=True):
    """the piece as a LITERAL / COPY parse, or None when it has no repeats worth it"""
    lib = _load(); n = a.size; lit = np.empty(n, a.dtype); run = np.empty(n, np.uint32); ln = np.empty(n, np.uint32); ds = np.empty(n, np.uint32); nl = ctypes.c_size_t(0)
    v2 = hasattr(lib, "fdli_lz_parse_opt2") and os.environ.get("MLCODEC_COPY_MODE") != "1"
    args = (a.ctypes.data, n, a.dtype.itemsize, lit.ctypes.data, run.ctypes.data, ln.ctypes.data, ds.ctypes.data, ctypes.byref(nl))
    nm = lib.fdli_lz_parse_opt2d(*args, *DEPTHS.get(copy, DEPTHS[True])) if v2 else lib.fdli_lz_parse_opt(*args)
    if nm == ctypes.c_size_t(-1).value or nm == 0 or nl.value > 0.9 * n:
        return None
    parts = [_plain(np.ascontiguousarray(lit[:nl.value]), signed, 0), _one(run[:nm], 0, 0), _one(ln[:nm], 0, 0), _one(ds[:nm], 0, 0)]
    return (LZ2 if v2 else LZ) + struct.pack("<IIIIIII", nl.value, nm, crc32(a), *map(len, parts)) + b"".join(parts)


PROBE = 1 << 15


def _worth_copy(a, plain_bits):
    """a greedy parse of three windows: is the copy description likely to be at least 15 % smaller than the plain one?"""
    lib = _load(); n = a.size; m = min(PROBE, n); est = 0.0; raw = 0.0
    lit = np.empty(m, a.dtype); run = np.empty(m, np.uint32); ln = np.empty(m, np.uint32); ds = np.empty(m, np.uint32); nl = ctypes.c_size_t(0)
    for start in sorted({0, max(0, (n - m) // 2), max(0, n - m)}):
        w = np.ascontiguousarray(a[start:start + m])
        nm = lib.fdli_lz_parse(w.ctypes.data, w.size, w.dtype.itemsize, lit.ctypes.data, run.ctypes.data, ln.ctypes.data, ds.ctypes.data, ctypes.byref(nl))
        if nm == ctypes.c_size_t(-1).value:
            return False
        est += nl.value * plain_bits + nm * 20.0; raw += w.size * plain_bits
    return est < 0.85 * raw


def _piece(a, signed, stride, copy=True):
    plain = _plain(a, signed, stride)
    if not copy or a.size < 64 or len(plain) * 16 < a.size:   # not wanted, tiny, or already under half a bit a value
        return plain
    if not _worth_copy(a, 8.0 * len(plain) / a.size):
        return plain
    c = _copy(a, signed, copy)
    return c if c is not None and len(c) < len(plain) else plain


def _uncopy(src, off, ln, out, par=False):
    """a copy-mode piece -> out (in place); a decoder code as from fdli_decode.
    Integrity: each of the four streams is checked by its own checksum of the decoded values, and the expansion is a
    deterministic function of them, so the crc32 of the output (still written) is not recomputed here."""
    lib = _load()
    if ln < 32:
        return -1
    nl, nm, crc, l0, l1, l2, l3 = struct.unpack("<IIIIIII", bytes(src[off + 4:off + 32]))
    if 32 + l0 + l1 + l2 + l3 != ln or nl > out.size or nm > out.size:
        return -1
    lit = np.empty(nl, out.dtype); run = np.empty(nm, np.uint32); le = np.empty(nm, np.uint32); ds = np.empty(nm, np.uint32); p = off + 32
    parts = []
    for arr, l in ((lit, l0), (run, l1), (le, l2), (ds, l3)):
        parts.append((arr, p, l)); p += l

    def one(x):
        arr, q, l = x
        return _part_decode(src, q, l, arr) if arr is lit else lib.fdli_decode(src.ctypes.data + q, l, arr.ctypes.data, arr.size, arr.dtype.itemsize)
    rcs = _map(one, parts, 4 if par and nl + 3 * nm > 1 << 17 else 1)
    if any(rcs):
        return next(r for r in rcs if r)
    expand = lib.fdli_lz_expand2 if bytes(src[off:off + 4]) == LZ2 else lib.fdli_lz_expand
    if expand(lit.ctypes.data, nl, run.ctypes.data, le.ctypes.data, ds.ctypes.data, nm, out.ctypes.data, out.size, out.dtype.itemsize):
        return -1
    return 0


def encode(a, stride=None, threads=None, copy=True):
    """integer / bool array -> bytes. stride: the row length of a grid (default: the last dimension of a 2-D+ array;
    0 for a plain sequence). copy=False: do not look for repeated runs (for streams known to have none, such as
    prediction residuals: the search costs time and finds nothing). copy=1024 or 4096: a deeper search for repeats
    (more candidates a position): smaller on token ids, slower to encode; decoding is not affected."""
    v = np.ascontiguousarray(a)
    if v.dtype.kind not in "iub" or v.dtype.itemsize not in (1, 2, 4, 8):
        raise TypeError("mlcodec.ints handles 8/16/32/64-bit integers and bools; got %s" % v.dtype)
    if stride is None:
        stride = v.shape[-1] if v.ndim >= 2 else 0
    flat = v.reshape(-1); n = flat.size
    if v.dtype.kind == "b":
        flat = flat.view(np.uint8)
    stride = int(stride) if 0 < int(stride) < n else 0
    piece = PIECE if not stride or stride >= PIECE else PIECE - PIECE % stride
    if copy and not stride and n > PIECE and _worth_copy(flat, 12.0):  # repeats across the array: a longer window per piece
        piece = PIECE_COPY
    cuts = list(range(0, n, piece)) or [0]
    signed = int(v.dtype.kind == "i")
    parts = _map(lambda c: _piece(flat[c:c + piece], signed, stride, copy), cuts, threads)
    return MAGIC + struct.pack("<QQI", n, piece, len(parts)) + b"".join(struct.pack("<Q", len(p)) for p in parts) + b"".join(parts)


def decode(blob, dtype, shape, threads=None):
    """bytes from encode() -> the array, bit for bit. Raises ValueError on a damaged or mismatched stream."""
    b = memoryview(blob)
    dt = np.dtype(dtype)
    if dt.kind not in "iub" or dt.itemsize not in (1, 2, 4, 8):
        raise TypeError("mlcodec.ints handles 8/16/32/64-bit integers and bools; got %s" % dt)
    if len(b) < 24 or bytes(b[:4]) != MAGIC:
        raise ValueError("not an mlcodec integer stream")
    n, piece, k = struct.unpack("<QQI", b[4:24])
    size = int(np.prod(shape, dtype=np.int64)) if len(tuple(shape)) else 1
    if n != size or piece < 1 or k != max(1, -(-n // piece)) or len(b) < 24 + 8 * k:
        raise ValueError("integer stream: holds %d values in %d pieces, asked for %d" % (n, k, size))
    lens = struct.unpack("<%dQ" % k, b[24:24 + 8 * k])
    if 24 + 8 * k + sum(lens) != len(b):
        raise ValueError("integer stream: truncated or with trailing bytes")
    out = np.empty(n, np.uint8 if dt.kind == "b" else dt)
    src = np.frombuffer(b, np.uint8)
    offs = np.concatenate([[24 + 8 * k], 24 + 8 * k + np.cumsum(lens)]).tolist()
    lib = _load()

    def one(i):
        o = out[i * piece:(i + 1) * piece]
        return _part_decode(src, offs[i], lens[i], o)
    if k == 1:
        rcs = [_part_decode(src, offs[0], lens[0], out[:piece], _threads(threads) > 1)]
    else:
        rcs = _map(one, range(k), threads)
    if any(rcs):
        rc = next(r for r in rcs if r)
        raise ValueError("integer stream: %s (decoder code %d)" % ("checksum mismatch of the decoded values" if rc == -7 else "damaged data", rc))
    if dt.kind == "b":
        if out.max(initial=0) > 1:
            raise ValueError("integer stream: a bool array holds a value above 1")
        out = out.view(np.bool_)
    return out.reshape(shape)
