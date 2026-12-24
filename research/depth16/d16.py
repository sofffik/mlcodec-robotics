"""d16 from Python: encode(frame uint16 h x w) -> bytes, decode(bytes, (h, w)). Research code."""
import ctypes, os, subprocess, sys, tempfile
import numpy as np
_s = os.path.join(os.path.dirname(os.path.abspath(__file__)), "d16.c"); _o = os.path.join(tempfile.mkdtemp(), "d16.dll" if os.name == "nt" else "d16.so")
subprocess.run([*([sys.executable, "-m", "ziglang", "cc"] if os.name == "nt" else ["cc"]), "-O3", "-shared", "-fPIC", *os.environ.get("D16_FLAGS", "").split(), _s, "-o", _o, "-lm"], check=True); _l = ctypes.CDLL(_o); _l.d16_encode.restype = ctypes.c_int64; _P = ctypes.c_void_p


_l.d16_model_size.restype = ctypes.c_int64; _z = _l.d16_model_size()


def encode(a, mode=-1, start=None, learn=False):
    """start: the state another frame left; learn=True returns (bytes, state left by this frame)"""
    a = np.ascontiguousarray(a, np.uint16); o = np.empty(9 * a.size + 80000, np.uint8); s = ctypes.create_string_buffer(_z) if learn else None
    n = _l.d16_encode(_P(a.ctypes.data), a.shape[1], a.shape[0], _P(o.ctypes.data), mode, start, s); b = o[:n].tobytes(); return (b, s) if learn else b


def decode(b, shape, start=None, learn=False):
    o = np.empty(shape, np.uint16); s = ctypes.create_string_buffer(_z) if learn else None
    if _l.d16_decode(ctypes.c_char_p(b), ctypes.c_int64(len(b)), shape[1], shape[0], _P(o.ctypes.data), start, s): raise ValueError("damaged depth frame")
    return (o, s) if learn else o


def encode_clip(x):
    """[bytes per frame]: the first frame alone; b"" for a copy of the frame before; the rest start from what the first one taught"""
    out = []; s = None
    for i, f in enumerate(x):
        if i and np.array_equal(f, x[i - 1]): out.append(b"")
        elif s is None: b, s = encode(f, learn=True); out.append(b)
        else: out.append(encode(f, start=s))
    return out


def decode_clip(p, shape):
    out = []; s = None
    for i, b in enumerate(p):
        if i and not b: out.append(out[-1])
        elif s is None: a, s = decode(b, shape, learn=True); out.append(a)
        else: out.append(decode(b, shape, start=s))
    return np.stack(out)
