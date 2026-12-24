"""mlcodec: lossless codec for machine-learning tensors (weights, checkpoints, fine-tunes stored against their base model).

    import mlcodec
    blob = mlcodec.compress(arr)                          # numpy float16 / float32 array, or a torch tensor (also bfloat16)
    blob = mlcodec.compress(arr, ref=old_arr)             # coded as a change against an earlier version of the same tensor
    arr2 = mlcodec.decompress(blob, arr.dtype, arr.shape, ref=old_arr)

    mlcodec.save_state("ckpt.fdls", state)                # state: dict name -> numpy array or torch tensor
    mlcodec.save_state("ckpt.fdls", state, prev=old)      # against a previous state (earlier checkpoint, base model)
    state2 = mlcodec.load_state("ckpt.fdls", prev=old)

    w = mlcodec.CheckpointWriter()                        # keeps a copy of the last saved state in memory:
    w.save("step1000.fdls", state)                        # each later save is coded against it without reading or decoding an old file

    mlcodec.compress_file("model.safetensors", "model.fdlt", base="base.safetensors")    # see mlcodec.st
    mlcodec.decompress_file("model.fdlt", "model.safetensors", base="base.safetensors")  # byte-identical file back

Every load is bit-exact. Float tensors (float32, float16, bfloat16) use the codec; everything else is stored as is.
level=0 (default) is the fast profile, level=1 the compact profile (smaller, slower to decode), level="auto:<MB/s>" picks per
block of 2^20 values whichever loads faster from storage of that speed (default 200 MB/s, this machine's thread count).
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md)."""
import os, json, struct, ctypes, hashlib
import numpy as np

__version__ = "0.2.12.post1"
FORMAT_VERSION = 1                 # frozen 2026-12-03 (SPEC.md, tag format-v1): a change of written bytes needs format version 2
FORMAT_PARTS = {"fdl4": 1, "FDL4STRM": 1, "FDLS0001": 1, "FDLT0001": 1, "FDLT2CKP": 2, "MLRSTEP1": 1, "MLCVERS1": 1,
                "FDLRULE1": 4, "FDLI": 3, "FDLGGUF1": 7}
_here = os.path.dirname(os.path.abspath(__file__))
def _load():
    names = ["fdl4.dll"] if os.name == "nt" else ["libfdl4.so", "libfdl4.dylib"]
    for d in (os.environ.get("FDL4_LIB_DIR", ""), os.path.join(_here, "_lib"), _here):
        for n in names:
            p = os.path.join(d, n)
            if d and os.path.exists(p): return ctypes.CDLL(p)
    raise OSError("mlcodec: the fdl4 library was not found next to the package; reinstall, or build it with build_lib.py")
_lib = _load()
_lib.fdl4_bound.restype = ctypes.c_size_t; _lib.fdl4_bound.argtypes = [ctypes.c_int, ctypes.c_size_t]
_lib.fdl4_encode2.restype = ctypes.c_size_t; _lib.fdl4_encode2.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int]
_lib.fdl4_trim.restype = None; _lib.fdl4_trim.argtypes = []
_lib.fdl4_encode3.restype = ctypes.c_size_t; _lib.fdl4_encode3.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_double]
_lib.fdl4_decode2.restype = ctypes.c_int; _lib.fdl4_decode2.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
THREADS = os.cpu_count() or 1
_W = {"float32": 32, "float16": 16, "bfloat16": 16}
_SMALL = 1 << 18                                            # tensors below this many values are coded on one thread
_HDR, _MAXBLK = 24, 1 << 20
_IDX_BY_VERSION = {0: 12, 1: 20}                            # index entry: offset u64, length u32 (+ 64-bit checksum of the decoded block in version 1)
_IDX = _IDX_BY_VERSION[0]                                   # entry size of the version-0 one-block streams the streaming container builds

class DecodeError(ValueError):
    """The coded data is damaged, or (for delta data) the reference is not the tensor it was saved against."""

def _check_blob(blob, dtype, shape, ref=None):
    """Validate an fdl4 bitstream header before handing it to C (never guess on corrupt input)."""
    b = np.frombuffer(blob, np.uint8)
    if dtype not in _W: raise TypeError("mlcodec.decompress/decode needs float32, float16 or bfloat16; got %s" % dtype)
    if b.size < _HDR or bytes(b[:4]) != b"FDL4": raise ValueError("not an mlcodec fdl4 bitstream")
    w = int(b[4]); n = int.from_bytes(bytes(b[8:16]), "little"); blk = int.from_bytes(bytes(b[16:24]), "little")
    want = int(np.prod(shape, dtype=np.int64)) if len(shape) else 1
    if w != _W[dtype]: raise ValueError("bitstream width %d does not match dtype %s (%d)" % (w, dtype, _W[dtype]))
    if n != want: raise ValueError("bitstream has %d values, but the requested shape has %d" % (n, want))
    if not blk or blk > _MAXBLK: raise ValueError("invalid fdl4 block size %d" % blk)
    if int(b[6]) not in _IDX_BY_VERSION: raise ValueError("unsupported fdl4 format version %d" % int(b[6]))
    idx = _IDX_BY_VERSION[int(b[6])]
    if b.size < _HDR + ((n + blk - 1) // blk) * idx:
        raise ValueError("truncated fdl4 bitstream: %d bytes, need at least %d" %
                         (b.size, _HDR + ((n + blk - 1) // blk) * idx))
    if ref is not None:
        r, rdt = _as_numpy(ref)
        if rdt != dtype or r.shape != tuple(shape) or r.size != want:
            raise ValueError("reference must have the same dtype and shape as the decoded tensor")

class Bf16Array(np.ndarray):
    """bfloat16 values held as a numpy int16 array (numpy has no bfloat16); make one with as_bf16(int16_array)"""

def _contig(a):
    """C-contiguous view/copy that preserves 0-d shape (np.ascontiguousarray promotes () to (1,))."""
    a = np.asarray(a)
    return a if a.flags.c_contiguous else np.array(a, order="C", copy=True)

def as_bf16(a): return _contig(a).view(np.int16).view(Bf16Array)

def _as_numpy(t):
    """numpy array or torch tensor -> (contiguous numpy array sharing memory where possible, dtype name)"""
    if hasattr(t, "_mlcodec_decode"): t = t._mlcodec_decode()   # a reference tensor kept coded (torch_ckpt._CodedRef)
    if isinstance(t, Bf16Array): return _contig(t.view(np.ndarray)), "bfloat16"
    if isinstance(t, np.ndarray): return _contig(t), str(t.dtype)
    import torch                                            # only needed when torch tensors are passed
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16: return _contig(t.view(torch.int16).numpy()), "bfloat16"
    return _contig(t.numpy()), str(t.dtype).replace("torch.", "")
def _from_numpy(a, dtype):
    if dtype == "bfloat16":
        try:
            import torch
            return torch.from_numpy(a).view(torch.bfloat16)
        except ImportError: return a.view(Bf16Array)
    return a
def _np_dtype(dtype): return np.dtype("int16") if dtype == "bfloat16" else np.dtype(dtype)

def _cast_bits(u, src, dst):
    """Bit patterns (uint16 / uint32) of a float tensor of type `src`, converted to type `dst`: float32, float16 or
    bfloat16. Used for references only: a tensor is coded against an earlier version stored in another float type.
    Widening is exact; narrowing rounds to nearest, ties to even, by IEEE conversion (float16) or by integer arithmetic
    on the bits (bfloat16), so every machine gets the same reference."""
    if src == dst: return u
    flat = np.ascontiguousarray(u).reshape(-1); out = np.empty(flat.size, np.uint16 if _W[dst] == 16 else np.uint32)
    for i in range(0, flat.size, 1 << 22):
        x = flat[i:i + (1 << 22)]
        f = x.view(np.float32) if src == "float32" else x.view(np.float16).astype(np.float32) if src == "float16" else (x.astype(np.uint32) << 16).view(np.float32)
        if dst == "float32": o = f.view(np.uint32)
        elif dst == "float16":
            with np.errstate(over="ignore", invalid="ignore"): o = f.astype(np.float16).view(np.uint16)
        else:
            b = f.view(np.uint32).astype(np.uint64)
            o = np.where((b & 0x7F800000) == 0x7F800000, b >> 16, (b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)   # infinities and NaNs keep their top half
        out[i:i + x.size] = o
    return out.reshape(u.shape)

def _cast_ref(r, src, dst):
    """A reference array of float type `src` as an array laid out like type `dst` (see _cast_bits)."""
    u = np.ascontiguousarray(r).view(np.uint16 if _W[src] == 16 else np.uint32)
    return _cast_bits(u, src, dst).view(_np_dtype(dst))

import threading
_tls = threading.local()
def _scratch(cap):
    """one output buffer per thread, reused from tensor to tensor (the result is copied or written out before the next call)"""
    b = getattr(_tls, "buf", None)
    if b is None or b.size < cap: b = np.empty(cap + cap // 8 + 4096, np.uint8); _tls.buf = b
    return b
def _auto_kb(level):
    """level -> (C level, kb). 0 fast, 1 compact; "auto" or "auto:<storage MB/s>" or "auto:<storage MB/s>:<decode threads>":
    every block takes the profile with the smaller estimated load time (stored bytes / storage speed + decode work / threads).
    Defaults: 200 MB/s and this machine's thread count."""
    if isinstance(level, str):
        parts = level.split(":")
        if parts[0] != "auto" or len(parts) > 3: raise ValueError("level must be 0, 1, 'auto', 'auto:<MB/s>' or 'auto:<MB/s>:<threads>'")
        mbps = float(parts[1]) if len(parts) > 1 and parts[1] else 200.0; th = float(parts[2]) if len(parts) > 2 else float(THREADS)
        if not (mbps > 0) or not (th >= 1): raise ValueError("auto: storage speed and threads must be positive")
        return 0, th * 1e9 / (mbps * 1e6)
    if level not in (0, 1, 2): raise ValueError("level must be 0, 1, 'auto', 'auto:<MB/s>' or 'auto:<MB/s>:<threads>'")
    return level, 0.0
def _encode_into(a, w, ref, threads, level):
    n = a.size; cap = _lib.fdl4_bound(w, n); out = _scratch(cap); lv, kb = _auto_kb(level)
    ln = _lib.fdl4_encode3(w, a.ctypes.data, ref.ctypes.data if ref is not None else None, n, out.ctypes.data, cap, threads, lv, kb)
    if not ln: raise RuntimeError("mlcodec: encode failed")
    return out, ln
_DECODE_ERRORS = {
    1: "not an fdl4 stream of a version this library reads",
    2: "the stream holds a different number of values than requested",
    3: "the stream's value width or block index does not match",
    4: "damaged data: a block could not be decoded",
    5: "checksum mismatch after decoding: the data is damaged, or the reference (prev / base) is not the tensor this was saved against",
}
def _decode_into(buf, a, ref, threads):
    """Decode into a (an array of 2- or 4-byte items). The C decoder checks its input and verifies a 64-bit checksum of every
    decoded block, so damaged data and a wrong reference are reported here instead of being returned as values."""
    rc = _lib.fdl4_decode2(a.dtype.itemsize * 8, buf.ctypes.data, buf.size, ref.ctypes.data if ref is not None else None, a.ctypes.data, a.size, threads)
    if rc: raise DecodeError("mlcodec: %s (code %d)" % (_DECODE_ERRORS.get(rc, "decode failed"), rc))

def compress(a, ref=None, threads=None, level=0):
    """one tensor -> bytes. ref: an earlier version of the same tensor (same dtype and shape)."""
    a, dt = _as_numpy(a)
    if dt not in _W: raise TypeError("mlcodec.compress handles float32, float16 and bfloat16; got %s" % dt)
    if ref is not None:
        ref, rdt = _as_numpy(ref)
        if rdt != dt or ref.shape != a.shape: raise ValueError("reference must have the same dtype and shape")
    out, ln = _encode_into(a, _W[dt], ref, threads or THREADS, level); return out[:ln].tobytes()
def decompress(blob, dtype, shape, ref=None, threads=None):
    dtype = str(dtype).replace("torch.", "")
    shape = tuple(int(x) for x in shape)
    _check_blob(blob, dtype, shape, ref)
    a = np.empty(shape, _np_dtype(dtype)); buf = np.frombuffer(blob, np.uint8)
    r = _as_numpy(ref)[0] if ref is not None else None
    _decode_into(buf, a, r, threads or THREADS); return _from_numpy(a, dtype)

# --- many tensors at once -----------------------------------------------------------
# A real checkpoint is hundreds of tensors, most of them smaller than one codec block (2^20 values), so the codec's own
# block threads have nothing to share. Tensors of at most one block are therefore coded one per pool thread (the C calls
# release the GIL); larger tensors use the codec's block threads. Results come back in the order of the jobs.
from concurrent.futures import ThreadPoolExecutor
_pools = {}
_WINDOW = 256 << 20                                         # raw bytes of small tensors in flight before their results are consumed
def _pool(threads):
    p = _pools.get(threads)
    if p is None: p = _pools[threads] = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="mlcodec")
    return p
def trim():
    """Release the working memory the codec keeps between calls (done automatically after every save_* / load_*):
    the library's per-thread scratch and this thread's output buffer (as large as the largest tensor coded)."""
    _lib.fdl4_trim()
    _tls.buf = None
def _run_window(fn, win, threads):
    if threads > 1 and len(win) > 1: return list(_pool(threads).map(fn, win))
    return [fn(j) for j in win]
def _encode_stream(jobs, threads, level):
    """jobs: iterable of (array, width, ref or None). Yields one payload (bytes-like) per job, in order.
    The payload of a multi-block tensor is a view that stays valid only until the next payload is requested."""
    def one(job):
        out, ln = _encode_into(job[0], job[1], job[2], 1, level); return out[:ln].tobytes()
    win, size = [], 0
    for job in jobs:
        if job[0].size > _MAXBLK:                           # two or more blocks: the codec's own threads
            for p in _run_window(one, win, threads): yield p
            win, size = [], 0
            out, ln = _encode_into(job[0], job[1], job[2], threads, level); yield memoryview(out)[:ln]
        else:
            win.append(job); size += job[0].nbytes
            if size >= _WINDOW:
                for p in _run_window(one, win, threads): yield p
                win, size = [], 0
    for p in _run_window(one, win, threads): yield p
def _decode_stream(jobs, threads):
    """jobs: iterable of (coded np.uint8 array, output array, ref or None). Decodes into the output arrays and yields them in order."""
    def one(job):
        _decode_into(job[0], job[1], job[2], 1); return job[1]
    win, size = [], 0
    for job in jobs:
        if job[1].size > _MAXBLK:
            for a in _run_window(one, win, threads): yield a
            win, size = [], 0
            _decode_into(job[0], job[1], job[2], threads); yield job[1]
        else:
            win.append(job); size += job[1].nbytes
            if size >= _WINDOW:
                for a in _run_window(one, win, threads): yield a
                win, size = [], 0
    for a in _run_window(one, win, threads): yield a

# --- streaming file-to-file codec -------------------------------------------------
# Blocks are independent in FDL4, so a tensor larger than RAM can be coded one block
# at a time. Memory use is O(block_values), not O(tensor). The stream is a container
# of ordinary fdl4 block payloads with a digest for each payload and each reference
# block; those digests are checked before the C decoder sees any bytes.
# Wrappers (.fdls/.fdlt) keep using load_tensor for random access inside a file.

_S_MAGIC = b"FDL4STRM"
_S_HDR = 48                                     # magic[8], width+config[2], version+flags[2], n[8], B[8], blocks[8], level[4], reserved[8]
_S_IDX = 48                                     # offset[8], len[4], count[4], payload digest[16], reference digest[16]
_S_VERSION = 1
_S_DTYPES = {"float32": 0, "float16": 1, "bfloat16": 2}
_ZERO16 = b"\0" * 16

def _shape_count(shape):
    shape = tuple(int(x) for x in shape)
    if any(x < 0 for x in shape): raise ValueError("shape must not contain negative dimensions")
    if not shape: return 1
    n = 1
    for x in shape: n *= x
    return n

def _stream_dtype(dtype):
    dtype = str(dtype).replace("torch.", "")
    if dtype not in _W: raise TypeError("streaming needs float32, float16 or bfloat16; got %s" % dtype)
    return dtype, _W[dtype], 2 if _W[dtype] == 16 else 4, _np_dtype(dtype)

def _stream_config(w):
    """Ask the C library for one valid fdl4 header, then cache its width/config bytes."""
    cache = getattr(_tls, "stream_headers", None)
    if cache is None: cache = {}; _tls.stream_headers = cache
    if w not in cache:
        a = np.zeros(1, np.dtype("<f4" if w == 32 else "<i2"))
        out, ln = _encode_into(a, w, None, 1, 0)
        header = bytes(out[:_HDR])
        if header[:4] != b"FDL4" or int(header[4]) != w or int(header[6]) not in _IDX_BY_VERSION or header[7] != 0:
            raise RuntimeError("mlcodec: C library returned an invalid fdl4 header")
        cache[w] = bytes(header[4:6])
    return cache[w]

def _digest(data):
    return hashlib.blake2b(data, digest_size=16).digest()

def _read_into(f, view, what):
    got = f.readinto(view)
    if got != view.nbytes:
        raise ValueError("truncated %s: expected %d bytes, got %d" % (what, view.nbytes, got))

def stream_compress(src, dst, dtype, shape, ref=None, level=0, block_values=_MAXBLK):
    """Raw tensor file -> streaming FDL4 container, one independent block at a time.

    ``ref`` is a raw file with the same byte length, used as the delta base.
    Only one block is in memory at a time; no full-tensor copy is made. The index
    stores a digest of each coded block and each reference block. Returns
    ``(coded_bytes, raw_bytes)``.
    """
    dtype, w, item, npdt = _stream_dtype(dtype)
    n = _shape_count(shape)
    if n < 1: raise ValueError("stream_compress needs at least one value")
    if block_values < 1 or block_values > _MAXBLK: raise ValueError("block_values must be in 1..%d" % _MAXBLK)
    if level not in (0, 1, 2): raise ValueError("level must be 0, 1 or 2")
    raw_size = n * item
    paths = [os.path.abspath(src), os.path.abspath(dst)]
    if ref is not None: paths.append(os.path.abspath(ref))
    if len(set(paths)) != len(paths): raise ValueError("stream_compress needs distinct input, output and ref paths")
    if os.path.getsize(src) != raw_size:
        raise ValueError("raw file is %d bytes, but %s %s needs %d" % (os.path.getsize(src), dtype, shape, raw_size))
    if ref is not None and os.path.getsize(ref) != raw_size:
        raise ValueError("reference file has %d bytes, expected %d" % (os.path.getsize(ref), raw_size))

    block_size = min(n, block_values)
    nblocks = (n + block_size - 1) // block_size
    config = _stream_config(w)
    header = bytearray(_S_HDR)
    header[0:8] = _S_MAGIC
    header[8:10] = config
    header[10] = _S_VERSION
    header[11] = _S_DTYPES[dtype]
    struct.pack_into("<QQQI", header, 12, n, block_size, nblocks, level)
    index = bytearray(nblocks * _S_IDX)
    with open(src, "rb") as inp, open(dst, "wb") as out:
        out.write(header); out.write(index)
        rfile = open(ref, "rb") if ref is not None else None
        try:
            for j in range(nblocks):
                off = j * block_size
                cnt = min(block_size, n - off)
                raw = np.empty(cnt * item, np.uint8)
                _read_into(inp, memoryview(raw), "raw block %d of %s" % (j, src))
                a = np.frombuffer(raw, npdt)
                r, rdig = None, _ZERO16
                if rfile is not None:
                    rraw = np.empty(cnt * item, np.uint8)
                    _read_into(rfile, memoryview(rraw), "reference block %d of %s" % (j, ref))
                    rdig = _digest(rraw)
                    r = np.frombuffer(rraw, npdt)
                coded, ln = _encode_into(a, w, r, 1, level)
                # _encode_into returns a complete one-block fdl4 file. The stream
                # stores only that block's payload; the container index is rebuilt.
                a64, l32 = struct.unpack_from("<QI", coded, _HDR)
                if a64 < _HDR + _IDX_BY_VERSION[int(coded[6])] or l32 < 1 or a64 + l32 > ln:
                    raise RuntimeError("mlcodec: C encoder returned an invalid block index")
                payload = memoryview(coded)[a64:a64 + l32]
                at = out.tell()
                out.write(payload)
                base = j * _S_IDX
                struct.pack_into("<QII", index, base, at, l32, cnt)
                index[base + 16:base + 32] = _digest(payload)
                index[base + 32:base + 48] = rdig
        finally:
            if rfile is not None: rfile.close()
        out.seek(len(header)); out.write(index)
    return os.path.getsize(dst), raw_size

def _read_stream_header(path, dtype):
    dtype, w, item, npdt = _stream_dtype(dtype)
    with open(path, "rb") as f:
        header = _read_exact(f, _S_HDR, "streaming header of %s" % path)
    if header[:8] != _S_MAGIC: raise ValueError("%s is not an mlcodec streaming file" % path)
    if header[10] != _S_VERSION: raise ValueError("unsupported streaming version %d" % header[10])
    if header[11] != _S_DTYPES[dtype]:
        raise ValueError("streaming dtype does not match requested dtype %s" % dtype)
    config = _stream_config(w)
    if header[8:10] != config:
        raise ValueError("streaming width/config %s does not match dtype %s" % (header[8:10].hex(), dtype))
    n, block_size, nblocks, level = struct.unpack_from("<QQQI", header, 12)
    if block_size < 1 or block_size > _MAXBLK:
        raise ValueError("invalid streaming block size %d" % block_size)
    if nblocks < 1 or nblocks > (n + block_size - 1) // block_size:
        raise ValueError("invalid streaming block count %d" % nblocks)
    return {"dtype": dtype, "width": w, "item": item, "npdt": npdt, "n": n,
            "block_size": block_size, "nblocks": nblocks, "level": level,
            "config": config, "header": header}

def stream_info(path):
    """Describe a `FDL4STRM` file without reading its payloads."""
    with open(path, "rb") as f:
        header = _read_exact(f, _S_HDR, "streaming header of %s" % path)
    if header[:8] != _S_MAGIC: raise ValueError("%s is not an mlcodec streaming file" % path)
    codes = {v: k for k, v in _S_DTYPES.items()}
    if header[11] not in codes: raise ValueError("unknown streaming dtype code %d" % header[11])
    meta = _read_stream_header(path, codes[header[11]])
    with open(path, "rb") as f:
        f.seek(_S_HDR)
        index = _read_exact(f, meta["nblocks"] * _S_IDX, "streaming index of %s" % path)
    return {"format": "FDL4STRM", "version": int(header[10]), "dtype": meta["dtype"],
            "values": meta["n"], "block_size": meta["block_size"],
            "blocks": meta["nblocks"], "level": meta["level"],
            "has_reference": any(index[j * _S_IDX + 32:j * _S_IDX + 48] != _ZERO16
                                 for j in range(meta["nblocks"]))}

def stream_decompress(src, dst, dtype, shape, ref=None):
    """Streaming FDL4 container -> raw tensor file, one independent block at a time.

    The whole bitstream is never held in memory. Every block payload and, when
    present, every reference block is checked against a BLAKE2b digest before the
    C decoder is called. Returns ``(raw_bytes, coded_bytes)``.
    """
    meta = _read_stream_header(src, dtype)
    w, item, npdt = meta["width"], meta["item"], meta["npdt"]
    n, block_size, nblocks = meta["n"], meta["block_size"], meta["nblocks"]
    n = _shape_count(shape)
    if meta["n"] != n:
        raise ValueError("stream has %d values, but the requested shape has %d" % (meta["n"], n))
    raw_size = n * item
    paths = [os.path.abspath(src), os.path.abspath(dst)]
    if ref is not None: paths.append(os.path.abspath(ref))
    if len(set(paths)) != len(paths): raise ValueError("stream_decompress needs distinct input, output and ref paths")
    if ref is not None and os.path.getsize(ref) != raw_size:
        raise ValueError("reference file has %d bytes, expected %d" % (os.path.getsize(ref), raw_size))

    with open(src, "rb") as f:
        f.seek(_S_HDR)
        index = _read_exact(f, nblocks * _S_IDX, "streaming index of %s" % src)
        f.seek(0, 2); coded_size = f.tell()
        data_start = _S_HDR + nblocks * _S_IDX
        if coded_size < data_start:
            raise ValueError("truncated streaming file: %d bytes" % coded_size)
        with open(dst, "wb") as out:
            rfile = open(ref, "rb") if ref is not None else None
            try:
                for j in range(nblocks):
                    off = j * block_size
                    cnt = min(block_size, n - off)
                    base = j * _S_IDX
                    a64, l32, stored = struct.unpack_from("<QII", index, base)
                    if stored != cnt:
                        raise ValueError("streaming block %d has %d values, expected %d" % (j, stored, cnt))
                    if a64 < data_start or l32 < 1 or a64 + l32 > coded_size:
                        raise ValueError("streaming block %d has an invalid range (%d, %d)" % (j, a64, l32))
                    f.seek(a64)
                    payload = _read_exact(f, l32, "streaming block %d of %s" % (j, src))
                    if _digest(payload) != bytes(index[base + 16:base + 32]):
                        raise ValueError("streaming block %d payload digest mismatch" % j)
                    rdig = bytes(index[base + 32:base + 48])
                    if rdig == _ZERO16:
                        if ref is not None:
                            raise ValueError("streaming file was written without a reference")
                        r = None
                    else:
                        if ref is None:
                            raise ValueError("streaming file needs a reference file")
                        rraw = np.empty(cnt * item, np.uint8)
                        rfile.seek(off * item)
                        _read_into(rfile, memoryview(rraw), "reference block %d of %s" % (j, ref))
                        if _digest(rraw) != rdig:
                            raise ValueError("streaming reference block %d digest mismatch" % j)
                        r = np.frombuffer(rraw, npdt)

                    mini = np.empty(_HDR + _IDX + l32, np.uint8)
                    mini[0:4] = np.frombuffer(b"FDL4", np.uint8)
                    mini[4:6] = np.frombuffer(meta["config"], np.uint8)
                    mini[6:8] = 0
                    struct.pack_into("<QQ", mini, 8, cnt, cnt)
                    struct.pack_into("<QI", mini, _HDR, _HDR + _IDX, l32)
                    mini[_HDR + _IDX:] = np.frombuffer(payload, np.uint8)
                    a = np.empty(cnt, npdt)
                    _decode_into(mini, a, r, 1)
                    out.write(memoryview(a).cast("B"))
            finally:
                if rfile is not None: rfile.close()
    return os.path.getsize(dst), coded_size

MAGIC = b"FDLS0001"

def _read_exact(f, n, what):
    b = f.read(n)
    if len(b) != n:
        raise ValueError("truncated %s: expected %d bytes, got %d" % (what, n, len(b)))
    return b

def _blob_digest(b):
    return hashlib.blake2b(memoryview(b).cast("B"), digest_size=16).hexdigest()

def _check_payload_digest(b, entry, path):
    want = entry.get("digest")
    if want is None:
        return                                      # files from before checksums stay readable
    got = _blob_digest(b)
    if got != want:
        raise ValueError("payload checksum mismatch for %s in %s" % (entry.get("name", entry.get("id", "?")), path))

def _read_meta_bounds(path):
    """Return (footer, footer_start) for FDLS0001, validating the tensor layout."""
    with open(path, "rb") as f:
        if f.read(8) != MAGIC:
            raise ValueError("%s is not an mlcodec state file" % path)
        f.seek(0, 2); size = f.tell()
        if size < 16: raise ValueError("%s is too short to be an mlcodec state file" % path)
        f.seek(-8, 2)
        n = struct.unpack("<Q", _read_exact(f, 8, "footer length of %s" % path))[0]
        if n > size - 16: raise ValueError("%s has an invalid footer length %d (file size %d)" % (path, n, size))
        footer_start = size - 8 - n
        f.seek(footer_start)
        meta = json.loads(_read_exact(f, n, "footer of %s" % path))
    end = 8
    for e in meta:
        off, ln = int(e["off"]), int(e["len"])
        if off < end or off + ln > footer_start:
            raise ValueError("%s has an inconsistent tensor layout (entry %s)" % (path, e["name"]))
        end = off + ln
    return meta, footer_start

def _read_meta(path):
    """Return the JSON footer of an FDLS0001 state file without decoding tensors."""
    return _read_meta_bounds(path)[0]
def save_state(path, state, prev=None, threads=None, level=0, fsync=False):
    """Write a dict of tensors. Returns (file bytes, raw bytes). File: magic, payloads, JSON footer, footer length."""
    threads = threads or THREADS; meta = []; raw_total = 0; plan = []
    for name, t in state.items():
        a, dt = _as_numpy(t); raw_total += a.nbytes; e = {"name": name, "dtype": dt, "shape": list(a.shape)}; job = None
        if dt in _W and a.size:
            ref = None
            if prev is not None and name in prev:
                r, rdt = _as_numpy(prev[name])
                if rdt == dt and r.shape == a.shape: ref = r
                elif rdt in _W and r.shape == a.shape: ref = _cast_ref(r, rdt, dt); e["ref_cast"] = rdt     # a reference of another float type
            job = (a, _W[dt], ref)
        plan.append((e, a, job)); meta.append(e)
    payloads = _encode_stream((job for _, _, job in plan if job is not None), threads, level)
    try:
        with open(path, "wb") as f:
            f.write(MAGIC)
            for e, a, job in plan:
                e["off"] = f.tell()
                if job is not None:                             # integrity: a checksum per block inside the stream
                    p = next(payloads); f.write(p); e.update(kind="fdl4", len=len(p), ref=job[2] is not None)
                else:
                    raw = a.tobytes(); f.write(raw); e.update(kind="raw", len=len(raw), ref=False, digest=_blob_digest(raw))
            foot = json.dumps(meta).encode(); f.write(foot); f.write(struct.pack("<Q", len(foot))); f.flush()
            if fsync: os.fsync(f.fileno())
            size = f.tell()
    finally: trim()
    return size, raw_total
def load_state(path, prev=None, threads=None):
    threads = threads or THREADS; out = {}
    meta, _ = _read_meta_bounds(path)
    with open(path, "rb") as f:
        def jobs():
            for e in meta:
                if e["kind"] != "fdl4": continue
                dt = e["dtype"]; shape = tuple(e["shape"])
                f.seek(e["off"]); payload = _read_exact(f, e["len"], "payload of %s in %s" % (e["name"], path))
                _check_payload_digest(payload, e, path)         # only files written by 0.2.1-0.2.6 carry one
                buf = np.frombuffer(payload, np.uint8); ref = None
                if e["ref"]:
                    if prev is None or e["name"] not in prev: raise ValueError("tensor %s was saved against a previous state; pass prev=" % e["name"])
                    ref, rdt = _as_numpy(prev[e["name"]]); want = e.get("ref_cast", dt)
                    if rdt != want or want not in _W or ref.shape != shape:
                        raise ValueError("wrong prev tensor %s: expected %s %s" % (e["name"], want, shape))
                    if want != dt: ref = _cast_ref(ref, want, dt)
                _check_blob(buf, dt, shape)
                yield buf, np.empty(shape, _np_dtype(dt)), ref
        decoded = _decode_stream(jobs(), threads)
        try:
            for e in meta:
                dt = e["dtype"]; shape = tuple(e["shape"])
                if e["kind"] == "fdl4": a = next(decoded)
                else:
                    a = np.empty(shape, _np_dtype(dt))
                    if a.size:
                        f.seek(e["off"]); raw = _read_exact(f, a.nbytes, "raw payload of %s in %s" % (e["name"], path))
                        _check_payload_digest(raw, e, path)
                        a = np.frombuffer(raw, _np_dtype(dt)).reshape(shape)
                out[e["name"]] = _from_numpy(a, dt)
        finally: trim()
    return out

def _is_bf16(v): return isinstance(v, Bf16Array) or (not isinstance(v, np.ndarray) and "bfloat16" in str(v.dtype))
class CheckpointWriter:
    """Keeps one copy of the last saved state in ordinary memory, so each save is coded as a change without touching any old file."""
    def __init__(self, threads=None, level=0): self.prev = None; self.threads = threads; self.level = level
    def save(self, path, state, fsync=False):
        r = save_state(path, state, prev=self.prev, threads=self.threads, level=self.level, fsync=fsync)
        self.prev = {k: (v.copy() if isinstance(v, np.ndarray) else v.detach().cpu().clone()) for k, v in state.items()}
        return r

