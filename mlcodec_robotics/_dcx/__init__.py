"""The coders DCXV (8 and 10-bit video) and DCX16 (16-bit depth), built into this package. Not a public interface.

A copy of a part of the author's own project https://github.com/sofffik/ffmpeg-dcx (sources: csrc/dcx, commit 03a3eaf), so that nothing
has to be installed by hand. The package called `dcx` on PyPI is somebody else's and is not used.
Copyright (c) 2026 Sofia Budman.
"""

import ctypes
import os

import numpy as np

__all__ = [
    "encode_depth16",
    "decode_depth16",
    "Depth16State",
    "VideoEncoder",
    "VideoDecoder",
    "FORMATS",
    "version",
    "DcxError",
]

FORMATS = {
    "yuv420p": 1,
    "yuv422p": 2,
    "yuv444p": 3,
    "gray": 4,
    "yuv420p10": 5,
    "yuv422p10": 6,
    "yuv444p10": 7,
    "gray10": 8,
}
_NAMES = {v: k for k, v in FORMATS.items()}
_ERRORS = {
    -1: "invalid argument",
    -2: "out of memory",
    -3: "corrupt or unsupported data",
    -4: "a non-key packet came before the first keyframe",
}


class DcxError(RuntimeError):
    pass


def _load():
    here = os.path.dirname(os.path.abspath(__file__))
    names = [n for n in sorted(os.listdir(here)) if n.startswith("_libdcx") and n.endswith((".so", ".dll", ".pyd"))]
    if not names:
        raise ImportError("the compiled video coder is missing in %s: install the package again with pip" % here)
    return ctypes.CDLL(os.path.join(here, names[0]))


_L = _load()
_u8p = ctypes.POINTER(ctypes.c_uint8)
_L.dcx_version.restype = ctypes.c_char_p
_L.dcx_free.argtypes = [ctypes.c_void_p]
_L.dcx_depth16_encode.argtypes = [
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_ssize_t,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(_u8p),
    ctypes.POINTER(ctypes.c_size_t),
    ctypes.c_int,
]
_L.dcx_depth16_decode.argtypes = [
    ctypes.c_char_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_ssize_t,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_int,
]
_L.dcx_depth16_needs_state.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
_L.dcx_depth16_state_free.argtypes = [ctypes.c_void_p]
_L.dcx_depth16_state_free.restype = None
_L.dcxv_encoder_create.restype = ctypes.c_void_p
_L.dcxv_encoder_create.argtypes = [ctypes.c_int] * 6
_L.dcxv_encode.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.POINTER(_u8p),
    ctypes.POINTER(ctypes.c_size_t),
    ctypes.POINTER(ctypes.c_int),
]
_L.dcxv_encoder_free.argtypes = [ctypes.c_void_p]
_L.dcxv_encoder_set_version.argtypes = [ctypes.c_void_p, ctypes.c_int]
_L.dcxv_decoder_create.restype = ctypes.c_void_p
_L.dcxv_decoder_create.argtypes = [ctypes.c_int, ctypes.c_int]
_L.dcxv_decoder_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_int]
_L.dcxv_decode.argtypes = [
    ctypes.c_void_p,
    ctypes.c_char_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_int),
]
_L.dcxv_packet_format.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
_L.dcxv_decoder_free.argtypes = [ctypes.c_void_p]


def version():
    return _L.dcx_version().decode()


def _check(rc):
    if rc < 0:
        raise DcxError(_ERRORS.get(rc, "error %d" % rc))
    return rc


def _take(ptr, size):
    try:
        return ctypes.string_at(ptr, size.value)
    finally:
        _L.dcx_free(ptr)


# ------------------------------------------------------------------ depth
class Depth16State:
    """What coding one 16-bit depth frame taught; other frames of the clip may start from it. Threads may share it."""

    def __init__(self, handle, _free=_L.dcx_depth16_state_free):
        self._h, self._free = handle, _free

    def __reduce__(self):  # a copy would free the same memory twice
        raise TypeError("a Depth16State cannot be copied or pickled")

    def __del__(self):
        h, self._h = getattr(self, "_h", None), None
        if h:
            self._free(h)


def _is_u16(a):
    return a.dtype.kind == "u" and a.dtype.itemsize == 2  # either byte order


def _size16(w, h):
    if not (0 < w < 65536 and 0 < h < 65536 and w * h <= 1 << 28):
        raise DcxError("depth16 frames have sides of 1 to 65535 and at most 2**28 pixels, not %s x %s" % (w, h))


def encode_depth16(depth, start=None, learn=False, threads=0):
    """2-D uint16 array (0 = no depth) -> bytes. start: the Depth16State of another frame of the same size,
    needed again to decode. learn=True returns (bytes, Depth16State). threads: 0 = one per CPU (a frame uses up to 4),
    1 = only the calling thread; the same bytes for any value."""
    a = np.asarray(depth)
    if a.ndim != 2 or not _is_u16(a):
        raise ValueError("depth must be a 2-D uint16 array")
    _size16(a.shape[1], a.shape[0])
    a = np.ascontiguousarray(a, dtype="=u2")
    out, size, left = _u8p(), ctypes.c_size_t(), ctypes.c_void_p()
    _check(
        _L.dcx_depth16_encode(
            a.ctypes.data,
            a.shape[1],
            a.shape[0],
            a.shape[1],
            start._h if start else None,
            ctypes.byref(left) if learn else None,
            ctypes.byref(out),
            ctypes.byref(size),
            threads,
        )
    )
    blob = _take(out, size)
    return (blob, Depth16State(left.value)) if learn else blob


def decode_depth16(blob, width, height, start=None, learn=False, threads=0):
    """bytes of encode_depth16 -> uint16 array; the pixels are checked, a damaged packet raises DcxError.
    start, learn, threads: as in encode_depth16"""
    _size16(width, height)
    out, left = np.empty((height, width), dtype=np.uint16), ctypes.c_void_p()
    _check(
        _L.dcx_depth16_decode(
            bytes(blob),
            len(blob),
            width,
            height,
            out.ctypes.data,
            width,
            start._h if start else None,
            ctypes.byref(left) if learn else None,
            threads,
        )
    )
    return (out, Depth16State(left.value)) if learn else out


# ------------------------------------------------------------------ video
def _plane_shapes(w, h, fmt):
    kind = (fmt - 1) % 4
    if kind == 3:
        return [(h, w)]
    cw = (w + 1) // 2 if kind in (0, 1) else w
    ch = (h + 1) // 2 if kind == 0 else h
    return [(h, w), (ch, cw), (ch, cw)]


class VideoEncoder:
    """dcxv encoder. format: one of FORMATS. Planes: uint8 for 8-bit formats, uint16 (0..1023) for 10-bit ones.
    version: bitstream version, 3 (default since 1.4; decodes 5-14x faster than 2 on x86-64 with AVX2, about +0.5 %
    size; needs libdcx 1.3 or later to decode) or 2."""

    def __init__(self, width, height, format="yuv420p", gop=12, slices=12, exhaustive=False, version=3):
        self.fmt = FORMATS[format] if isinstance(format, str) else int(format)
        self.width, self.height = width, height
        self.dtype = np.uint16 if self.fmt >= 5 else np.uint8
        self.shapes = _plane_shapes(width, height, self.fmt)
        self._h = _L.dcxv_encoder_create(width, height, self.fmt, gop, slices, 1 if exhaustive else 0)
        if not self._h:
            raise DcxError("cannot create the encoder (size or format)")
        _check(_L.dcxv_encoder_set_version(self._h, int(version)))

    def encode(self, *planes):
        """encode the next frame; returns (packet bytes, is_keyframe)"""
        if len(planes) != len(self.shapes):
            raise ValueError("expected %d planes" % len(self.shapes))
        arrs = []
        for p, s in zip(planes, self.shapes):
            a = np.ascontiguousarray(p, dtype=self.dtype)
            if a.shape != s:
                raise ValueError("plane shape %s, expected %s" % (a.shape, s))
            arrs.append(a)
        ptrs = (ctypes.c_void_p * 3)(*([a.ctypes.data for a in arrs] + [None] * (3 - len(arrs))))
        strides = (ctypes.c_ssize_t * 3)(*([a.strides[0] for a in arrs] + [0] * (3 - len(arrs))))
        out, size, key = _u8p(), ctypes.c_size_t(), ctypes.c_int()
        _check(_L.dcxv_encode(self._h, ptrs, strides, ctypes.byref(out), ctypes.byref(size), ctypes.byref(key)))
        return _take(out, size), bool(key.value)

    def close(self):
        if self._h:
            _L.dcxv_encoder_free(self._h)
            self._h = None

    __del__ = close


class VideoDecoder:
    def __init__(self, width, height, threads=0):
        """threads: decoding threads, 0 = one per CPU (default), 1 = the calling thread only. Same frames for any
        value; a stream decodes on at most as many threads as it has slices."""
        self.width, self.height = width, height
        self._h = _L.dcxv_decoder_create(width, height)
        if not self._h:
            raise DcxError("cannot create the decoder")
        _check(_L.dcxv_decoder_set_threads(self._h, int(threads)))

    def decode(self, packet):
        """decode one packet; returns a tuple of planes (uint8 or uint16 arrays)"""
        packet = bytes(packet)
        fmt = _check(_L.dcxv_packet_format(packet, len(packet)))
        dt = np.uint16 if fmt >= 5 else np.uint8
        arrs = [np.empty(s, dtype=dt) for s in _plane_shapes(self.width, self.height, fmt)]
        ptrs = (ctypes.c_void_p * 3)(*([a.ctypes.data for a in arrs] + [None] * (3 - len(arrs))))
        strides = (ctypes.c_ssize_t * 3)(*([a.strides[0] for a in arrs] + [0] * (3 - len(arrs))))
        _check(_L.dcxv_decode(self._h, packet, len(packet), ptrs, strides, None))
        return tuple(arrs)

    def close(self):
        if self._h:
            _L.dcxv_decoder_free(self._h)
            self._h = None

    __del__ = close
