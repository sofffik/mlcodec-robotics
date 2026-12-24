"""Tables through the whole-number rules: a monitoring table of rates, and a file of fixed-size records.

    import mlcodec.rules as rules
    blob = rules.encode_table(a)                  # a: float64, shape (rows, columns): one row per scrape
    b = rules.decode_table(blob)                  # the same array, bit for bit
    blob = rules.encode_records(data, dtype)      # data: bytes; dtype: the record layout as a numpy structured dtype
    data2 = rules.decode_records(blob)            # the same bytes

A monitoring export (Prometheus node exporter through Grafana, and anything else that stores rates) holds columns that
no decimal grid fits, because they are RATES: a whole counter increase divided by the scrape window. What is
recovered, per column, in this order:
  const    one value
  grid     value = (base + n * g) / M for a decimal M (memory in pages, percentages with two decimals)
  count    value = n * 1000 / T, n a whole counter increase, T the scrape window in milliseconds SHARED BY THE ROW
           (one stream for the table: 20000 on 99.5 % of the rows of the set this was found on)
  fcount   the increase of a counter kept in seconds as a float: a whole multiple of 2^-K (K per block of rows), that
           multiple being n * 2^K / D plus a small rounding term, divided by the window, and the decimal text CUT at 16
           decimals by the exporter
  other    the column through `rules.encode` (its own rule, ranks, a rule with listed exceptions, or the plain fallback)
  copy     byte for byte an earlier column: only that column's number
Rows that do not fit their column's rule are kept as they are (row number + 8 bytes) when they are under 3 % of it.

A record file is cut into its fields; each float field goes through `rules.encode`, each whole-number field is
divided by its common divisor and goes to the integer coder, each byte field becomes dictionary numbers. The layout is
given by the caller, as it is to every table coder.

The searches and rebuilds are C (`src_c/fdlr.c`); the numpy reference of each is in `tests/ref_rules.py`.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""
import os
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from . import ints, _fdlr

TABLE_MAGIC = b"FDLRTAB1"
RECORD_MAGIC = b"FDLRREC1"
BLOCK = 4096                                   # rows per K of a float counter
MAX_EXC = 0.03


def _rules():
    from . import rules
    return rules


def _threads(threads):
    return max(1, int(threads or os.cpu_count() or 1))


def _need_c():
    if not _fdlr.available():
        raise OSError("mlcodec: tables need the fdlr library (build_lib.py)")


# ---------------------------------------------------------------- one whole-number stream
def _put(a, level, threads, effort, stride=0):
    """int64 stream -> bytes: its common divisor, then the shortest back end of rules._code"""
    R = _rules()
    a = np.ascontiguousarray(a, np.int64)
    g = _fdlr.gcd(a) if a.size else 1
    w, blob = R._code(a // g if g > 1 else a, level, threads, stride, effort) if a.size else (0, b"")
    if g > 1 and effort >= 1:                      # the divided stream is not always the shorter one for the integer coder
        w1, blob1 = R._code(a, level, threads, stride, effort)   # (sao magnitudes, all multiples of 10: 5.12 bits divided, 4.90 as they are)
        if len(blob1) < len(blob):
            g, w, blob = 1, w1, blob1
    return struct.pack("<qBQ", g, w, len(blob)) + blob


class _Reader:
    def __init__(self, b, what):
        self.b = memoryview(b); self.p = 0; self.what = what

    def take(self, n):
        if n < 0 or self.p + n > len(self.b):
            raise ValueError("%s: truncated" % self.what)
        out = self.b[self.p:self.p + n]; self.p += n
        return out

    def unpack(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))

    def stream(self, n, threads=1):
        """the int64 stream of n values written by _put: its bytes are taken now, a function that decodes them is returned"""
        g, w, ln = self.unpack("<qBQ")
        blob = bytes(self.take(ln)); what = self.what

        def job():
            if n == 0:
                return np.zeros(0, np.int64)
            if g < 1:
                raise ValueError("%s: damaged divisor" % what)
            a = _rules()._uncode(w, blob, n, threads)
            if a.size != n:
                raise ValueError("%s: a stream of another length" % what)
            return a * g if g > 1 else a
        return job


def _pool(jobs, threads):
    """run the deferred decoders of a container: one after another, or on a pool of threads"""
    if threads <= 1 or len(jobs) < 2:
        return [j() for j in jobs]
    with ThreadPoolExecutor(min(threads, len(jobs))) as ex:
        return [f.result() for f in [ex.submit(j) for j in jobs]]


def _exceptions(v, esc):
    """the rows a column's rule does not fit: their row numbers (as differences) and their 8 bytes each"""
    idx = np.flatnonzero(esc)
    return idx, np.ascontiguousarray(v[idx]).tobytes()


def _put_exc(idx, raw, level, threads, effort):
    return struct.pack("<I", idx.size) + (_put(np.diff(idx, prepend=0), level, threads, effort) if idx.size else b"") + raw


def _get_exc(rd, n):
    """-> a function giving (row numbers, their float64 values)"""
    k, = rd.unpack("<I")
    if k > n:
        raise ValueError("%s: more exceptions than rows" % rd.what)
    if not k:
        return lambda: (np.zeros(0, np.int64), np.zeros(0, np.float64))
    st = rd.stream(k); raw = np.frombuffer(rd.take(8 * k), np.float64); what = rd.what

    def job():
        idx = np.cumsum(st())
        if idx.min() < 0 or idx.max() >= n:
            raise ValueError("%s: an exception points outside the table" % what)
        return idx, raw
    return job


# ---------------------------------------------------------------- the monitoring table
def encode_table(a, level=1, threads=None, effort=1, explain=None):
    """float64 array (rows, columns) -> bytes. explain: a list that receives one line per column (what was found)."""
    _need_c()
    R = _rules()
    v = np.asarray(a)
    if v.dtype != np.float64 or v.ndim != 2:
        raise TypeError("encode_table takes a float64 array of shape (rows, columns); got %s %s" % (v.dtype, v.shape))
    cols = np.ascontiguousarray(v.T)               # one column after another
    nrows, ncols = v.shape
    t = _threads(threads)
    head = TABLE_MAGIC + struct.pack("<BQII", 1, nrows, ncols, BLOCK)
    tail = struct.pack("<I", ints.crc32(cols))
    notes = [""] * ncols
    if nrows == 0 or ncols == 0:
        return head + b"\0" + tail
    kind = [None] * ncols; body = [None] * ncols
    seen = {}                                      # a column that is byte for byte an earlier one: kind 5, the number of that column
    for j in range(ncols):                         # (a real export: 29 of 90 network columns are copies, a bond and its members)
        key = hash(cols[j].tobytes())
        for i in seen.get(key, ()):
            if np.array_equal(cols[i].view(np.int64), cols[j].view(np.int64)):
                kind[j] = 5; body[j] = struct.pack("<I", i); notes[j] = "same as column %d" % i
                break
        else:
            seen.setdefault(key, []).append(j)

    def first(j):                                  # const, the decimal grid, or left for the rate search
        c = cols[j]
        if kind[j] is not None:
            return
        if (c.view(np.int64) == c.view(np.int64)[0]).all():
            kind[j] = 0; body[j] = c[:1].tobytes(); notes[j] = "const"
            return
        g = _fdlr.grid(c)
        if g is not None:
            kind[j] = 1; body[j] = struct.pack("<qqq", g[1], g[2], g[3]) + _put(g[0], level, 1, effort); notes[j] = "grid (%d + n * %d) / %d" % (g[3], g[2], g[1])
    run = (lambda f, it: list(map(f, it))) if t == 1 else (lambda f, it: list(ex.map(f, it)))
    ex = ThreadPoolExecutor(t) if t > 1 else None
    try:
        run(first, range(ncols))
        left = [j for j in range(ncols) if kind[j] is None and np.isfinite(cols[j]).all()]
        Tw = base = None
        if left:
            Tw, base = _fdlr.windows(cols[left])

        def rate(j):
            c = cols[j]
            r = _fdlr.count_fwd(c, Tw)
            if r is not None:
                n, d, esc = r; idx, raw = _exceptions(c, esc)
                kind[j] = 2; body[j] = _put(n, level, 1, effort) + _put(d, level, 1, effort) + _put_exc(idx, raw, level, 1, effort)
                notes[j] = "counter increase per window; correction nonzero on %.1f %% of rows; %d exceptions" % (100 * np.mean(d != 0), idx.size)
                return
            r = _fdlr.fcount_fwd(c, Tw, BLOCK)
            if r is not None:
                n, J, dq, Kb, Dd, esc = r; idx, raw = _exceptions(c, esc)
                kind[j] = 3
                body[j] = (struct.pack("<q", Dd) + _put(Kb.astype(np.int64), level, 1, effort) + _put(n, level, 1, effort) + _put(J, level, 1, effort)
                           + _put(dq, level, 1, effort) + _put_exc(idx, raw, level, 1, effort))
                notes[j] = "float counter, step 1/%d s, resolution 2^-%d..2^-%d; %d exceptions" % (Dd, Kb.min(), Kb.max(), idx.size)
        if Tw is not None:
            run(rate, left)

        def other(j):
            if kind[j] is None:
                blob = R.encode(cols[j], level, 1, effort=effort)
                kind[j] = 4; body[j] = struct.pack("<Q", len(blob)) + blob
                if explain is not None:
                    notes[j] = "own rule: " + R.explain(cols[j])[:90]
        run(other, range(ncols))
    finally:
        if ex is not None:
            ex.shutdown()
    used = Tw is not None and any(k in (2, 3) for k in kind)
    win = b"\1" + struct.pack("<q", base) + _put(Tw - base, level, t, effort) if used else b"\0"
    if explain is not None:
        if used:
            explain.append("shared scrape window: base %d ms, %.2f %% of rows differ from it" % (base, 100 * np.mean(Tw != base)))
        explain.extend(notes)
    return head + win + b"".join(bytes([k]) + b for k, b in zip(kind, body)) + tail


def decode_table(blob, threads=None):
    """bytes from encode_table() -> the float64 array (rows, columns), bit for bit; ValueError on a damaged stream"""
    _need_c()
    b = memoryview(blob)
    if len(b) < 8 + 17 + 5 or bytes(b[:8]) != TABLE_MAGIC:
        raise ValueError("not an mlcodec rule table")
    try:
        out = _decode_table(b[:-4], threads)
    except ValueError:
        raise
    except Exception as e:
        raise ValueError("rule table: damaged data (%s)" % type(e).__name__)
    if ints.crc32(out) != struct.unpack("<I", bytes(b[-4:]))[0]:
        raise ValueError("rule table: checksum mismatch of the decoded values")
    return np.ascontiguousarray(out.T)


def _decode_table(b, threads):
    R = _rules()
    rd = _Reader(b, "rule table"); rd.take(8)
    ver, nrows, ncols, block = rd.unpack("<BQII")
    if ver != 1 or block < 1 or nrows > 1 << 40 or ncols > 1 << 24 or nrows * ncols > 1 << 40:
        raise ValueError("rule table: damaged header")
    t = _threads(threads)
    out = np.empty((ncols, nrows), np.float64)
    has_w, = rd.unpack("<B")
    if nrows == 0 or ncols == 0:
        return out
    Tw = None
    if has_w == 1:
        base, = rd.unpack("<q")
        Tw = rd.stream(nrows, t)() + base
    elif has_w != 0:
        raise ValueError("rule table: damaged window flag")
    jobs = []                                      # one deferred decoder per column: the bytes are cut here, decoded on the pool
    copies = {}

    def column(j, k, parts, extra):
        def job():
            if k == 1:
                col = _fdlr.grid_apply(parts[0](), extra[0], extra[1], extra[2], np.float64)
            elif k == 2:
                col = _fdlr.count_inv(parts[0](), parts[1](), Tw)
            elif k == 3:
                Kb = parts[0]()
                if Kb.size and (Kb.min() < 0 or Kb.max() > 62):
                    raise ValueError("rule table: damaged float-counter resolution")
                col = _fdlr.fcount_inv(parts[1](), parts[2](), parts[3](), Kb.astype(np.uint8), extra[0], Tw, block)
            else:
                col = R.decode(extra[0], 1)
                if col.shape != (nrows,) or col.dtype != np.float64:
                    raise ValueError("rule table: a column of another shape")
            if k in (2, 3):
                idx, raw = parts[-1]()
                col[idx] = raw
            out[j] = col
        return job
    for j in range(ncols):
        k, = rd.unpack("<B")
        if k == 0:
            out[j] = np.frombuffer(rd.take(8), np.float64)[0]
        elif k == 1:
            M, g, base = rd.unpack("<qqq")
            if M < 1 or g < 1:
                raise ValueError("rule table: damaged grid")
            jobs.append(column(j, k, [rd.stream(nrows)], (M, g, base)))
        elif k in (2, 3):
            if Tw is None:
                raise ValueError("rule table: a rate column without the window stream")
            if k == 2:
                jobs.append(column(j, k, [rd.stream(nrows), rd.stream(nrows), _get_exc(rd, nrows)], ()))
            else:
                Dd, = rd.unpack("<q")
                jobs.append(column(j, k, [rd.stream(-(-nrows // block)), rd.stream(nrows), rd.stream(nrows), rd.stream(nrows), _get_exc(rd, nrows)], (Dd,)))
        elif k == 4:
            ln, = rd.unpack("<Q")
            jobs.append(column(j, k, [], (rd.take(ln),)))
        elif k == 5:
            src, = rd.unpack("<I")
            if src >= j or src in copies:
                raise ValueError("rule table: a copy of a column that is not there yet")
            copies[j] = src
        else:
            raise ValueError("rule table: unknown column kind %d" % k)
    if rd.p != len(rd.b):
        raise ValueError("rule table: trailing bytes")
    _pool(jobs, t)
    for j, src in copies.items():
        out[j] = out[src]
    return out


# ---------------------------------------------------------------- fixed-size records
def _fields(dtype):
    """(offset, base dtype) of every leaf field of a structured dtype, in offset order; nested and array fields are
    opened up to their items"""
    out = []

    def walk(dt, off):
        if dt.names:
            for name in dt.names:
                sub, o = dt.fields[name][:2]
                walk(sub, off + o)
        elif dt.subdtype:
            item, shape = dt.subdtype
            for k in range(int(np.prod(shape))):
                walk(item, off + k * item.itemsize)
        else:
            out.append((off, dt))
    walk(np.dtype(dtype), 0)
    return sorted(out, key=lambda f: f[0])


def encode_records(data, dtype, offset=0, level=1, threads=None, effort=1, explain=None):
    """bytes holding `offset` header bytes and then fixed-size records laid out as `dtype` -> bytes.

    Float fields are searched for a whole-number rule, whole-number fields are divided by their common divisor, byte
    fields become dictionary numbers; header bytes, bytes after the last whole record and bytes of a record that no
    field covers are kept as they are. Fields may be of either byte order."""
    _need_c()
    R = _rules()
    data = bytes(data)
    dt = np.dtype(dtype)
    if dt.itemsize < 1 or offset < 0 or offset > len(data):
        raise ValueError("encode_records: a record layout of %d bytes and a header of %d on %d bytes of data" % (dt.itemsize, offset, len(data)))
    rs = dt.itemsize; nrec = (len(data) - offset) // rs; t = _threads(threads)
    body = data[offset:offset + nrec * rs]
    fields = _fields(dt)
    cover = np.zeros(rs, bool)
    for off, f in fields:
        if cover[off:off + f.itemsize].any():
            raise ValueError("encode_records: overlapping fields")
        cover[off:off + f.itemsize] = True
    gaps = []                                      # bytes of a record that belong to no field (padding)
    p = 0
    while p < rs:
        if cover[p]:
            p += 1; continue
        q = p
        while q < rs and not cover[q]:
            q += 1
        gaps.append((p, np.dtype("V%d" % (q - p)))); p = q
    fields = sorted(fields + gaps, key=lambda f: f[0])
    notes = []

    def one(f):
        off, fd = f
        col = _fdlr.split(body, nrec, rs, off, fd.itemsize, np.dtype("V%d" % fd.itemsize) if fd.kind == "V" else fd) if nrec else np.zeros(0, fd)
        code = fd.str.encode()
        hdr = struct.pack("<IB", off, len(code)) + code
        if fd.kind == "f" and fd.itemsize in (4, 8):
            native = col.astype(fd.newbyteorder("="))
            blob = R.encode(native, level, 1, effort=effort)
            if explain is not None:
                notes.append((off, "%-6s at %3d: %s" % (fd.str, off, R.explain(native)[:100])))
            return hdr + b"\0" + struct.pack("<Q", len(blob)) + blob
        if fd.kind in "iu" and fd.itemsize in (1, 2, 4, 8) and not (fd.kind == "u" and fd.itemsize == 8):
            notes.append((off, "%-6s at %3d: whole numbers" % (fd.str, off)))
            return hdr + b"\1" + _put(col.astype(np.int64), level, 1, effort)
        raw = np.frombuffer(col.tobytes(), np.uint8).reshape(nrec, fd.itemsize) if nrec else np.zeros((0, fd.itemsize), np.uint8)
        if fd.itemsize <= 8 and nrec:                 # a short byte field: dictionary numbers, the dictionary in sorted order
            key = np.zeros((nrec, 8), np.uint8); key[:, 8 - fd.itemsize:] = raw
            u, ids = np.unique(key.view(">u8").ravel(), return_inverse=True)
            if u.size <= max(256, nrec // 8):
                notes.append((off, "%-6s at %3d: %d distinct byte strings" % (fd.str, off, u.size)))
                dic = u.astype(">u8").view(np.uint8).reshape(-1, 8)[:, 8 - fd.itemsize:].tobytes()
                return hdr + b"\2" + struct.pack("<I", u.size) + dic + _put(ids, level, 1, effort)
        notes.append((off, "%-6s at %3d: bytes as they are" % (fd.str, off)))
        blob = ints.encode(raw, threads=1) if nrec else b""
        return hdr + b"\3" + struct.pack("<Q", len(blob)) + blob
    if t == 1 or len(fields) < 2:
        parts = [one(f) for f in fields]
    else:
        with ThreadPoolExecutor(min(t, len(fields))) as ex:
            parts = list(ex.map(one, fields))
    if explain is not None:
        explain.extend(text for _, text in sorted(notes))
    tailb = data[offset + nrec * rs:]
    return (RECORD_MAGIC + struct.pack("<BQQQIH", 1, len(data), offset, nrec, rs, len(fields)) + data[:offset] + struct.pack("<I", len(tailb)) + tailb
            + b"".join(parts) + struct.pack("<I", ints.crc32(data)))


def decode_records(blob, threads=None):
    """bytes from encode_records() -> the original bytes; ValueError on a damaged stream"""
    _need_c()
    b = memoryview(blob)
    if len(b) < 8 + 31 + 8 or bytes(b[:8]) != RECORD_MAGIC:
        raise ValueError("not an mlcodec record stream")
    try:
        out = _decode_records(b[:-4], threads)
    except ValueError:
        raise
    except Exception as e:
        raise ValueError("record stream: damaged data (%s)" % type(e).__name__)
    if ints.crc32(out) != struct.unpack("<I", bytes(b[-4:]))[0]:
        raise ValueError("record stream: checksum mismatch of the decoded bytes")
    return out


def _decode_records(b, threads):
    R = _rules()
    rd = _Reader(b, "record stream"); rd.take(8)
    ver, total, offset, nrec, rs, nf = rd.unpack("<BQQQIH")
    if ver != 1 or rs < 1 or total > 1 << 40 or offset > total or nrec > (total - offset) // rs:
        raise ValueError("record stream: damaged header")
    head = bytes(rd.take(offset))
    tl, = rd.unpack("<I")
    tailb = bytes(rd.take(tl))
    if offset + nrec * rs + tl != total:
        raise ValueError("record stream: damaged lengths")
    t = _threads(threads)
    jobs = []                                      # one deferred decoder per field

    def field(off, fd, k, part, extra):
        def job():
            if k == 0:
                # the CRC of the whole record stream covers it; rank and rule bodies write straight into the records
                col = R._decode(part, 1, False, (fd, rec, rs, off, nrec) if nrec else None)
                if col is None:
                    return
                if col.shape != (nrec,) or col.dtype.itemsize != fd.itemsize:
                    raise ValueError("record stream: a float field of another shape")
                col = col.astype(fd, copy=False)
            elif k == 1:                                   # whole numbers and dictionary numbers go straight into the records
                v = part()
                if nrec:
                    _fdlr.ints_into(v, fd, rec, rs, off)
                return
            elif k == 2:
                ids = part()
                if nrec:
                    _fdlr.lookup_into(ids, extra, rec, rs, off)
                return
            else:
                raw = ints.decode(part, np.uint8, (nrec, fd.itemsize), 1) if nrec else np.zeros((0, fd.itemsize), np.uint8)
                col = np.ascontiguousarray(raw).view("V%d" % fd.itemsize).ravel()
            if nrec:
                _fdlr.join(col, rec, rs, off)          # fields do not overlap (checked below): the threads write disjoint bytes
        return job
    cover = np.zeros(rs, bool)
    for _ in range(nf):
        off, cl = rd.unpack("<IB")
        fd = np.dtype(bytes(rd.take(cl)).decode("ascii"))
        k, = rd.unpack("<B")
        if fd.itemsize < 1 or off + fd.itemsize > rs or cover[off:off + fd.itemsize].any():
            raise ValueError("record stream: a field outside the record or over another field")
        cover[off:off + fd.itemsize] = True
        if k == 0:
            ln, = rd.unpack("<Q")
            if fd.kind != "f":
                raise ValueError("record stream: damaged field type")
            jobs.append(field(off, fd, k, rd.take(ln), None))
        elif k == 1:
            if fd.kind not in "iu":
                raise ValueError("record stream: damaged field type")
            jobs.append(field(off, fd, k, rd.stream(nrec), None))
        elif k == 2:
            nu, = rd.unpack("<I")
            if fd.itemsize > 8 or nu < 1 or nu > max(nrec, 1):
                raise ValueError("record stream: damaged dictionary")
            dic = np.frombuffer(rd.take(nu * fd.itemsize), np.uint8).reshape(nu, fd.itemsize)
            jobs.append(field(off, fd, k, rd.stream(nrec), dic))
        elif k == 3:
            ln, = rd.unpack("<Q")
            jobs.append(field(off, fd, k, bytes(rd.take(ln)), None))
        else:
            raise ValueError("record stream: unknown field kind %d" % k)
    if rd.p != len(rd.b):
        raise ValueError("record stream: trailing bytes")
    out = bytearray(total)                          # one buffer: the fields are written straight into its record part
    out[:offset] = head; out[offset + nrec * rs:] = tailb
    rec = np.frombuffer(out, np.uint8, nrec * rs, offset)
    _pool(jobs, t)
    return bytes(out)


# ---------------------------------------------------------------- calibrated images back to whole counts
CAL_MAGIC = b"FDLRCAL1"
CAL_FORMS = {"sdss": 0, "ratio": 1}


def _cal_args(img, gain, back):
    a = np.asarray(img)
    if a.dtype != np.float32 or a.ndim != 2:
        raise TypeError("encode_calibrated takes a float32 image (rows, columns); got %s %s" % (a.dtype, a.shape))
    g = np.ascontiguousarray(gain, np.float32)
    if g.shape not in ((a.shape[1],), a.shape):
        raise ValueError("gain must hold one value a column or one a pixel; got %s for an image %s" % (g.shape, a.shape))
    b = None if back is None else np.ascontiguousarray(back, np.float32)
    if b is not None and b.shape != a.shape:
        raise ValueError("back must have the image's shape")
    return np.ascontiguousarray(a), g, b


def encode_calibrated(img, gain, back=None, form="sdss", level=1, threads=None, effort=1, explain=None):
    """A calibrated float32 image as the whole detector counts it was computed from -> bytes, or None when under 97 %
    of the pixels are reproduced. The calibration is NOT stored: decode_calibrated takes the same `gain` and `back`
    (survey archives ship them next to the image).

    form "sdss":  pixel = round_k(float32((float32(n) - back) * gain)); gain one value a column (the frame's calibration
                  vector), back the sky image (`rules.sky_image`), k found from the image (SDSS keeps 9 mantissa bits).
    form "ratio": pixel = float32(float32(n) / gain), 0 where gain <= 0; gain one value a pixel (GALEX: intensity =
                  counts / exposure).
    Pixels that no count reproduces are kept as they are (position + bits)."""
    _need_c()
    R = _rules()
    a, g, b = _cal_args(img, gain, back)
    f = CAL_FORMS[form]
    if a.size == 0:
        return None
    drop = _fdlr.cal_drop(a) if f == 0 else 0
    n, esc = _fdlr.cal_fwd(a, g, b, f, drop)
    k = int(esc.sum())
    if explain is not None:
        explain.append("form %s, %d low mantissa bits dropped, counts %d..%d, %d of %d pixels kept as they are" % (form, drop, n.min(), n.max(), k, a.size))
    if k > MAX_EXC * a.size:
        return None
    idx = np.flatnonzero(esc.ravel())
    body = _put(n.ravel(), level, _threads(threads), effort, stride=a.shape[1])
    exc = struct.pack("<Q", k) + (_put(np.diff(idx, prepend=0), level, 1, effort) + _put(R._ordi(a.ravel()[idx]), level, 1, effort) if k else b"")
    return (CAL_MAGIC + struct.pack("<BBBBQQ", 1, f, drop, int(g.ndim == 2) | (2 if b is not None else 0), a.shape[0], a.shape[1]) + body + exc
            + struct.pack("<I", ints.crc32(a)))


def decode_calibrated(blob, gain, back=None, threads=None):
    """bytes from encode_calibrated() and the same calibration -> the float32 image, bit for bit. ValueError on a damaged
    stream, and on a calibration that is not the one used to write it (the checksum of the image fails)."""
    _need_c()
    R = _rules()
    bm = memoryview(blob)
    if len(bm) < 8 + 20 + 4 or bytes(bm[:8]) != CAL_MAGIC:
        raise ValueError("not an mlcodec calibrated-image stream")
    try:
        rd = _Reader(bm[:-4], "calibrated image"); rd.take(8)
        ver, f, drop, flags, H, W = rd.unpack("<BBBBQQ")
        if ver != 1 or f not in (0, 1) or drop > 23 or H * W > 1 << 36:
            raise ValueError("calibrated image: damaged header")
        g = np.ascontiguousarray(gain, np.float32); b = None if back is None else np.ascontiguousarray(back, np.float32)
        if g.shape != ((H, W) if flags & 1 else (W,)) or (b is None) != (not flags & 2) or (b is not None and b.shape != (H, W)):
            raise ValueError("calibrated image: the calibration given does not have the shape the stream was written with")
        n = rd.stream(H * W, _threads(threads))()
        k, = rd.unpack("<Q")
        if k > H * W:
            raise ValueError("calibrated image: damaged exception count")
        out = _fdlr.cal_inv(n.reshape(H, W), g, b, f, drop).reshape(-1) if H * W else np.zeros(0, np.float32)
        if k:
            idx = np.cumsum(rd.stream(k)()); raw = R._unordi(rd.stream(k)(), np.float32)
            if idx.min() < 0 or idx.max() >= H * W:
                raise ValueError("calibrated image: an exception points outside the image")
            out[idx] = raw
        if rd.p != len(rd.b):
            raise ValueError("calibrated image: trailing bytes")
    except ValueError:
        raise
    except Exception as e:
        raise ValueError("calibrated image: damaged data (%s)" % type(e).__name__)
    if ints.crc32(out) != struct.unpack("<I", bytes(bm[-4:]))[0]:
        raise ValueError("calibrated image: checksum mismatch (damaged stream, or another calibration than the one it was written with)")
    return out.reshape(H, W)


def sky_image(grid, yinterp, xinterp):
    """the sky image of an SDSS frame from its ALLSKY grid and the YINTERP / XINTERP positions (linear, edges held)"""
    _need_c()
    return _fdlr.bilinear(grid, yinterp, xinterp)
