"""The C side of mlcodec.rules (library fdlr, `src_c/fdlr.c`): thin ctypes wrappers, numpy arrays in and out.

Every function here has a numpy twin in `mlcodec.rules` / `mlcodec._rules_py` that gives the same whole numbers; the
tests compare the two. Nothing here codes bytes: the whole numbers go to `mlcodec.ints`.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""
import ctypes, os
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
_lib = None
P = ctypes.c_void_p; Z = ctypes.c_size_t; I64 = ctypes.c_int64


class Rule(ctypes.Structure):
    _fields_ = [("ref", ctypes.c_double), ("step", ctypes.c_double), ("nmin", I64), ("ncorr", ctypes.c_uint64),
                ("form", ctypes.c_int32), ("levels", ctypes.c_int32), ("corr", ctypes.POINTER(I64))]


def _load():
    global _lib
    if _lib is not None:
        return _lib
    names = ["fdlr.dll"] if os.name == "nt" else ["libfdlr.so", "libfdlr.dylib"]
    for d in (os.environ.get("FDL4_LIB_DIR", ""), os.path.join(_here, "_lib"), _here):
        for n in names:
            p = os.path.join(d, n)
            if d and os.path.exists(p):
                L = ctypes.CDLL(p)
                L.fdlr_free.restype = None; L.fdlr_free.argtypes = [P]
                L.fdlr_detect.restype = ctypes.c_int; L.fdlr_detect.argtypes = [P, Z, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.POINTER(Rule), P]
                L.fdlr_apply.restype = ctypes.c_int; L.fdlr_apply.argtypes = [P, Z, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, P, Z, ctypes.c_int, I64, P]
                L.fdlr_apply_into.restype = ctypes.c_int; L.fdlr_apply_into.argtypes = [P, Z, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, P, Z, ctypes.c_int, I64, P, Z, Z]
                L.fdlr_gcd.restype = I64; L.fdlr_gcd.argtypes = [P, Z]
                L.fdlr_cal_drop.restype = ctypes.c_int; L.fdlr_cal_drop.argtypes = [P, Z]
                L.fdlr_cal_fwd.restype = I64; L.fdlr_cal_fwd.argtypes = [P, Z, Z, P, ctypes.c_int, P, ctypes.c_int, ctypes.c_int, P, P]
                L.fdlr_cal_inv.restype = None; L.fdlr_cal_inv.argtypes = [P, Z, Z, P, ctypes.c_int, P, ctypes.c_int, ctypes.c_int, P]
                L.fdlr_bilinear.restype = None; L.fdlr_bilinear.argtypes = [P, Z, Z, P, Z, P, Z, P]
                L.fdlr_outliers.restype = I64; L.fdlr_outliers.argtypes = [P, Z, ctypes.c_int, ctypes.c_double, ctypes.c_double, P]
                L.fdlr_rank.restype = I64; L.fdlr_rank.argtypes = [P, Z, ctypes.c_int, P, P, Z]
                L.fdlr_unrank.restype = ctypes.c_int; L.fdlr_unrank.argtypes = [P, Z, P, Z, ctypes.c_int, P]
                L.fdlr_grid.restype = ctypes.c_int; L.fdlr_grid.argtypes = [P, Z, ctypes.c_int, P, ctypes.POINTER(I64), ctypes.POINTER(I64), ctypes.POINTER(I64)]
                L.fdlr_grid_apply.restype = None; L.fdlr_grid_apply.argtypes = [P, Z, I64, I64, I64, ctypes.c_int, P]
                L.fdlr_cut16.restype = I64; L.fdlr_cut16.argtypes = [ctypes.c_double]
                L.fdlr_q2f.restype = ctypes.c_double; L.fdlr_q2f.argtypes = [I64]
                L.fdlr_windows.restype = ctypes.c_int; L.fdlr_windows.argtypes = [P, Z, Z, P, ctypes.POINTER(I64)]
                L.fdlr_count_fwd.restype = I64; L.fdlr_count_fwd.argtypes = [P, Z, P, P, P, P]
                L.fdlr_count_inv.restype = None; L.fdlr_count_inv.argtypes = [P, P, P, Z, P]
                L.fdlr_fcount_fwd.restype = I64; L.fdlr_fcount_fwd.argtypes = [P, Z, P, Z, P, P, P, P, ctypes.POINTER(I64), P]
                L.fdlr_fcount_inv.restype = ctypes.c_int; L.fdlr_fcount_inv.argtypes = [P, P, P, P, Z, I64, P, Z, Z, P]
                L.fdlr_med_fwd.restype = None; L.fdlr_med_fwd.argtypes = [P, Z, Z, P]
                L.fdlr_med_inv.restype = None; L.fdlr_med_inv.argtypes = [P, Z, Z, P]
                L.fdlr_split.restype = None; L.fdlr_split.argtypes = [P, Z, Z, Z, Z, P]
                L.fdlr_join.restype = None; L.fdlr_join.argtypes = [P, Z, Z, Z, Z, P]
                L.fdlr_ordi.restype = None; L.fdlr_ordi.argtypes = [P, Z, ctypes.c_int, P]
                L.fdlr_unordi.restype = None; L.fdlr_unordi.argtypes = [P, Z, ctypes.c_int, P]
                L.fdlr_addblk.restype = None; L.fdlr_addblk.argtypes = [P, Z, P, Z]
                L.fdlr_lookup_into.restype = ctypes.c_int; L.fdlr_lookup_into.argtypes = [P, Z, P, Z, Z, P, Z, Z]
                L.fdlr_ints_into.restype = None; L.fdlr_ints_into.argtypes = [P, Z, Z, ctypes.c_int, P, Z, Z]
                _lib = L
                return L
    raise OSError("mlcodec: the fdlr library was not found next to the package; reinstall, or build it with build_lib.py")


def available():
    try:
        _load(); return True
    except OSError:
        return False


def _i64(a):
    return np.ascontiguousarray(a, np.int64)


def detect(v, noise, max_bits):
    """v: contiguous float32 / float64, any shape -> dict(ref, step, form, nmin, n, corr, levels) or None"""
    L = _load(); v = np.ascontiguousarray(v); n = np.empty(v.size, np.int64); r = Rule()
    rc = L.fdlr_detect(v.ctypes.data, v.size, v.dtype.itemsize, float(noise), int(max_bits), ctypes.byref(r), n.ctypes.data)
    if rc < 0:
        raise MemoryError("mlcodec.rules: the step search ran out of memory on %d values" % v.size)
    if rc == 0:
        return None
    try:
        corr = np.ctypeslib.as_array(r.corr, shape=(int(r.ncorr),)).copy()
    finally:
        L.fdlr_free(r.corr)
    return {"ref": float(r.ref), "step": float(r.step), "form": int(r.form), "nmin": int(r.nmin), "n": n, "corr": corr, "levels": bool(r.levels)}


def apply(n, ref, step, form, dtype, corr, levels, nmin):
    """the floats back; raises ValueError when a whole number points outside the level table"""
    L = _load(); n = _i64(n); corr = _i64(corr); out = np.empty(n.size, dtype)
    if L.fdlr_apply(n.ctypes.data, n.size, float(ref), float(step), int(form), out.dtype.itemsize, corr.ctypes.data, corr.size, int(bool(levels)), int(nmin), out.ctypes.data):
        raise ValueError("rule stream: a whole number points outside the correction table")
    return out


def apply_into(n, ref, step, form, dtype, corr, levels, nmin, rec, recsize, offset):
    """apply(), each value written straight into the field at `offset` of nrec records of `recsize` bytes in rec"""
    L = _load(); n = _i64(n); corr = _i64(corr); w = np.dtype(dtype).itemsize
    if n.size and (offset + w > recsize or rec.size < (n.size - 1) * recsize + offset + w):
        raise ValueError("apply_into: record buffer too small")
    if L.fdlr_apply_into(n.ctypes.data, n.size, float(ref), float(step), int(form), w, corr.ctypes.data, corr.size, int(bool(levels)), int(nmin), rec.ctypes.data, recsize, offset):
        raise ValueError("rule stream: a whole number points outside the correction table")


def outliers(v, noise, tol):
    """v: finite float32 / float64 -> bool mask of the values off the grid the rest sits on, or None"""
    L = _load(); v = np.ascontiguousarray(v); esc = np.zeros(v.size, np.uint8)
    k = L.fdlr_outliers(v.ctypes.data, v.size, v.dtype.itemsize, float(noise), float(tol), esc.ctypes.data)
    if k < 0:
        raise MemoryError("mlcodec.rules: out of memory")
    return esc.view(np.bool_) if k > 0 else None


def rank(v, maxdict):
    """-> (ranks uint32, the distinct values in order) or None when there are more than maxdict of them"""
    L = _load(); v = np.ascontiguousarray(v); rk = np.empty(v.size, np.uint32); dic = np.empty(max(1, min(maxdict, v.size)), v.dtype)
    d = L.fdlr_rank(v.ctypes.data, v.size, v.dtype.itemsize, rk.ctypes.data, dic.ctypes.data, dic.size)
    if d < 0:
        raise MemoryError("mlcodec.rules: out of memory")
    return (rk, dic[:d].copy()) if d else None


def unrank(rk, dic):
    L = _load(); rk = _i64(rk); dic = np.ascontiguousarray(dic); out = np.empty(rk.size, dic.dtype)
    if L.fdlr_unrank(rk.ctypes.data, rk.size, dic.ctypes.data, dic.size, dic.dtype.itemsize, out.ctypes.data):
        raise ValueError("rule stream: a rank points outside the dictionary")
    return out


def grid(v):
    """-> (m, M, g, base) with v == dtype((base + m * g) / M) bit for bit, m >= 0, or None"""
    L = _load(); v = np.ascontiguousarray(v); n = np.empty(v.size, np.int64); M = I64(0); g = I64(0); base = I64(0)
    if not L.fdlr_grid(v.ctypes.data, v.size, v.dtype.itemsize, n.ctypes.data, ctypes.byref(M), ctypes.byref(g), ctypes.byref(base)):
        return None
    return n, int(M.value), int(g.value), int(base.value)


def grid_apply(n, M, g, base, dtype):
    L = _load(); n = _i64(n); out = np.empty(n.size, dtype)
    L.fdlr_grid_apply(n.ctypes.data, n.size, int(M), int(g), int(base), out.dtype.itemsize, out.ctypes.data)
    return out


def gcd(a):
    a = _i64(a); return int(_load().fdlr_gcd(a.ctypes.data, a.size))


def cut16(g):
    return int(_load().fdlr_cut16(float(g)))


def q2f(q):
    return float(_load().fdlr_q2f(int(q)))


def windows(cols):
    """cols: float64, shape (ncols, nrows) -> (Tw int64 per row or None, base)"""
    L = _load(); c = np.ascontiguousarray(cols, np.float64); Tw = np.empty(c.shape[1], np.int64); base = I64(0)
    rc = L.fdlr_windows(c.ctypes.data, c.shape[0], c.shape[1], Tw.ctypes.data, ctypes.byref(base))
    if rc < 0:
        raise MemoryError("mlcodec.rules: out of memory")
    return (Tw if rc else None), int(base.value)


def count_fwd(v, Tw):
    """-> (n, d, esc) or None"""
    L = _load(); v = np.ascontiguousarray(v, np.float64); Tw = _i64(Tw); n = np.empty(v.size, np.int64); d = np.empty(v.size, np.int64); esc = np.empty(v.size, np.uint8)
    if L.fdlr_count_fwd(v.ctypes.data, v.size, Tw.ctypes.data, n.ctypes.data, d.ctypes.data, esc.ctypes.data) < 0:
        return None
    return n, d, esc.view(np.bool_)


def count_inv(n, d, Tw):
    L = _load(); n = _i64(n); d = _i64(d); Tw = _i64(Tw); out = np.empty(n.size, np.float64)
    L.fdlr_count_inv(n.ctypes.data, d.ctypes.data, Tw.ctypes.data, n.size, out.ctypes.data)
    return out


def fcount_fwd(v, Tw, bk):
    """-> (n, J, dq, Kb, Dd, esc) or None"""
    L = _load(); v = np.ascontiguousarray(v, np.float64); Tw = _i64(Tw); N = v.size
    n = np.empty(N, np.int64); J = np.empty(N, np.int64); dq = np.empty(N, np.int64); Kb = np.empty(-(-N // bk), np.uint8); esc = np.empty(N, np.uint8); Dd = I64(0)
    rc = L.fdlr_fcount_fwd(v.ctypes.data, N, Tw.ctypes.data, bk, n.ctypes.data, J.ctypes.data, dq.ctypes.data, Kb.ctypes.data, ctypes.byref(Dd), esc.ctypes.data)
    if rc == -2:
        raise MemoryError("mlcodec.rules: out of memory")
    if rc < 0:
        return None
    return n, J, dq, Kb, int(Dd.value), esc.view(np.bool_)


def fcount_inv(n, J, dq, Kb, Dd, Tw, bk):
    L = _load(); n = _i64(n); J = _i64(J); dq = _i64(dq); Tw = _i64(Tw); Kb = np.ascontiguousarray(Kb, np.uint8); out = np.empty(n.size, np.float64)
    if L.fdlr_fcount_inv(n.ctypes.data, J.ctypes.data, dq.ctypes.data, Kb.ctypes.data, Kb.size, int(Dd), Tw.ctypes.data, n.size, bk, out.ctypes.data):
        raise ValueError("rule stream: damaged float-counter parameters")
    return out


def med_fwd(a):
    L = _load(); a = _i64(a); r = np.empty(a.shape, np.int64)
    L.fdlr_med_fwd(a.ctypes.data, a.shape[0], a.shape[1], r.ctypes.data)
    return r


def med_inv(r):
    L = _load(); r = _i64(r); a = np.empty(r.shape, np.int64)
    L.fdlr_med_inv(r.ctypes.data, r.shape[0], r.shape[1], a.ctypes.data)
    return a


def split(buf, nrec, recsize, offset, width, dtype):
    L = _load(); src = np.frombuffer(buf, np.uint8); out = np.empty(nrec, dtype)
    L.fdlr_split(src.ctypes.data, nrec, recsize, offset, width, out.ctypes.data)
    return out


def join(col, rec, recsize, offset):
    """col: contiguous array of nrec fixed-width items; rec: writable uint8 array of nrec * recsize bytes"""
    L = _load(); col = np.ascontiguousarray(col)
    L.fdlr_join(col.ctypes.data, col.shape[0], recsize, offset, col.dtype.itemsize, rec.ctypes.data)


def cal_drop(img):
    img = np.ascontiguousarray(img, np.float32); return int(_load().fdlr_cal_drop(img.ctypes.data, img.size))


def cal_fwd(img, gain, back, form, drop):
    """-> (counts int64 [H][W], esc bool [H][W])"""
    L = _load(); img = np.ascontiguousarray(img, np.float32); H, W = img.shape; gain = np.ascontiguousarray(gain, np.float32)
    back = None if back is None else np.ascontiguousarray(back, np.float32); n = np.empty((H, W), np.int64); esc = np.empty((H, W), np.uint8)
    L.fdlr_cal_fwd(img.ctypes.data, H, W, gain.ctypes.data, int(gain.ndim == 2), None if back is None else back.ctypes.data, int(form), int(drop), n.ctypes.data, esc.ctypes.data)
    return n, esc.view(np.bool_)


def cal_inv(counts, gain, back, form, drop):
    L = _load(); n = _i64(counts); H, W = n.shape; gain = np.ascontiguousarray(gain, np.float32)
    back = None if back is None else np.ascontiguousarray(back, np.float32); img = np.empty((H, W), np.float32)
    L.fdlr_cal_inv(n.ctypes.data, H, W, gain.ctypes.data, int(gain.ndim == 2), None if back is None else back.ctypes.data, int(form), int(drop), img.ctypes.data)
    return img


def bilinear(grid, yi, xi):
    L = _load(); grid = np.ascontiguousarray(grid, np.float32); yi = np.ascontiguousarray(yi, np.float32); xi = np.ascontiguousarray(xi, np.float32)
    out = np.empty((yi.size, xi.size), np.float32)
    L.fdlr_bilinear(grid.ctypes.data, grid.shape[0], grid.shape[1], yi.ctypes.data, yi.size, xi.ctypes.data, xi.size, out.ctypes.data)
    return out


def ordi(x):
    """floats as sign-magnitude ordered integers (int64), in C"""
    L = _load(); x = np.ascontiguousarray(x); out = np.empty(x.size, np.int64)
    L.fdlr_ordi(x.ctypes.data, x.size, x.dtype.itemsize, out.ctypes.data); return out


def unordi(o, dtype):
    L = _load(); o = _i64(o); dtype = np.dtype(dtype); out = np.empty(o.size, dtype)
    L.fdlr_unordi(o.ctypes.data, o.size, dtype.itemsize, out.ctypes.data); return out


def addblk(r, lo, blk):
    """r[i] += lo[i // blk], in place (r int64, writable)"""
    L = _load(); lo = _i64(lo)
    if r.dtype != np.int64 or not r.flags.c_contiguous or not r.flags.writeable or lo.size * blk < r.size:
        raise ValueError("addblk: bad arrays")
    L.fdlr_addblk(r.ctypes.data, r.size, lo.ctypes.data, blk); return r


def lookup_into(rk, dic, rec, recsize, offset):
    """rec[i * recsize + offset : + w] = dic[rk[i]] for byte rows dic (nd, w); ValueError on a rank outside the dictionary"""
    L = _load(); rk = _i64(rk); dic = np.ascontiguousarray(dic, np.uint8)
    if rk.size and (offset + dic.shape[1] > recsize or rec.size < (rk.size - 1) * recsize + offset + dic.shape[1]):
        raise ValueError("lookup_into: record buffer too small")
    if L.fdlr_lookup_into(rk.ctypes.data, rk.size, dic.ctypes.data, dic.shape[0], dic.shape[1], rec.ctypes.data, recsize, offset):
        raise ValueError("record stream: a dictionary number outside the dictionary")


def ints_into(v, dtype, rec, recsize, offset):
    """whole numbers written as the integer field `dtype` (either byte order) straight into the records"""
    L = _load(); v = _i64(v); dt = np.dtype(dtype)
    if v.size and (offset + dt.itemsize > recsize or rec.size < (v.size - 1) * recsize + offset + dt.itemsize):
        raise ValueError("ints_into: record buffer too small")
    L.fdlr_ints_into(v.ctypes.data, v.size, dt.itemsize, int(dt.byteorder == ">" or (dt.byteorder == "=" and np.little_endian is False)), rec.ctypes.data, recsize, offset)
