import sys, os, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, d16
r = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0); n = 0; t = time.time()
while time.time() - t < 20:
    h, w = r.integers(1, 90, 2); k = r.integers(0, 7); y, x = np.mgrid[:h, :w]
    a = [lambda: r.integers(0, 65536, (h, w)), lambda: 800 + 3 * x + 5 * y + r.integers(-3, 4, (h, w)), lambda: (70000 / (5 + (x + y + r.integers(0, 2, (h, w))) // 3)), lambda: np.zeros((h, w)), lambda: np.full((h, w), r.integers(0, 65536)), lambda: r.choice([0, 1, 65535], (h, w)), lambda: r.integers(0, 2, (h, w)) * 65535][k]()
    a = a * (r.integers(1, 5, (h, w)) / 4 if r.random() < .2 else 1); a = np.clip(a, 0, 65535).astype(np.uint16)
    if r.random() < .6: a = a * (r.random((h, w)) < r.random()).astype(np.uint16)
    for m in (-1, 0, 1): b = d16.encode(a, m); assert np.array_equal(d16.decode(b, a.shape), a), (h, w, k, m); n += 1
    c = np.stack([a, a, a[::-1], a[:, ::-1], np.zeros_like(a), a]); assert np.array_equal(d16.decode_clip(d16.encode_clip(c), a.shape), c); n += 1
print("exact round trips", n)
y, x = np.mgrid[:240, :424]; a = (900 + 3 * x + 5 * y + r.integers(-2, 3, x.shape)).astype("u2"); a[60:90, 80:200] = 0
t = time.time(); b = d16.encode(a); e = time.time() - t; t = time.time(); d16.decode(b, a.shape); print("percent", round(100 * len(b) / a.nbytes, 2), "enc, dec MB/s", round(a.nbytes / e / 1e6, 1), round(a.nbytes / (time.time() - t) / 1e6, 1))
