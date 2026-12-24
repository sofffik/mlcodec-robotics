"""Independently readable episodes with one shared part: real bytes, every decode compared bit for bit.

    python bench_shared.py DATA_DIR NAME OUT.json [BENCH_DIR]     DATA_DIR and bench_cpu.py: sofffik/mlcodec, benchmarks/robotics

ours           model + repeats + blocks + 4 bytes of index per block, as the package writes them
pcodec shared  pcodec's wrapped format: one chunk header per channel, one page per episode (page index not charged)
zstd dict      zstd 19, a 110 KB dictionary trained on the same episodes, dictionary charged
half           ours, model trained on every other episode, the rest coded with it: what new recordings would cost
"""

import json
import sys
import time
import numpy as np

sys.path.insert(0, sys.argv[4] if len(sys.argv) > 4 else ".")
from bench_cpu import BLOCK, cpu, load
from mlcodec_robotics.codec import Model, train
from mlcodec_robotics.container import _code
from mlcodec_robotics.repeats import Repeats


def groups(data, name):
    """[(channels, block edges, channels of each field)], one per row count; channels of different types may share a group"""
    A, ids, info = load(data, name)
    if ids is not None:
        return [
            (
                [a[:, i].copy() for a in A for i in range(a.shape[1])],
                np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(ids)],
                [a.shape[1] for a in A],
            )
        ]
    by = {}
    for a in A:
        g = by.setdefault(len(a), ([], []))
        g[0].extend(a[:, i].copy() for i in range(a.shape[1]))
        g[1].append(a.shape[1])
    return [(v, np.r_[np.arange(0, n, BLOCK), n], w) for n, (v, w) in by.items()]


def pcodec_shared(X, e, level=12):
    from pcodec import ChunkConfig, PagingSpec, wrapped

    lens = np.diff(e).tolist()
    total = 0
    te = td = 0
    pick = sorted(range(len(lens)), key=lambda i: (i * 7919) % len(lens))[:200]
    for x in X:
        t = time.perf_counter()
        fc = wrapped.FileCompressor()
        head = fc.write_header()
        cc = fc.chunk_compressor(x, ChunkConfig(compression_level=level, paging_spec=PagingSpec.exact_page_sizes(lens)))
        meta = cc.write_meta()
        pages = [cc.write_page(i) for i in range(len(lens))]
        te += time.perf_counter() - t
        total += len(head) + len(meta) + sum(map(len, pages))
        fd, _ = wrapped.FileDecompressor.new(head)
        cd, _ = fd.chunk_decompressor(meta, f"f{8 * x.itemsize}")
        best = 9e9
        for _ in range(3):  # best of three, as for this package
            T = 0
            for i in pick:
                y = np.empty(-(-lens[i] // 256) * 256, x.dtype)
                t = time.perf_counter()
                cd.read_page_into(pages[i], lens[i], y)
                T += time.perf_counter() - t
                assert y[: lens[i]].tobytes() == x[e[i] : e[i + 1]].tobytes()
            best = min(best, T)
        td += best
    raw = sum(x.nbytes for x in X)
    part = sum(lens[i] for i in pick) / len(X[0]) * raw
    return dict(bytes=total, encode_MBps=round(raw / te / 1e6, 1), decode_MBps=round(part / td / 1e6, 1))


def zstd_dict(X, e, size=112640):
    import zstandard as zs

    parts = [b"".join(x[s:t].tobytes() for x in X) for s, t in zip(e[:-1], e[1:])]
    try:
        d = zs.train_dictionary(min(size, sum(map(len, parts)) // 20), parts)
    except zs.ZstdError:
        return None
    c = zs.ZstdCompressor(level=19, dict_data=d)
    u = zs.ZstdDecompressor(dict_data=d)
    z = [c.compress(p) for p in parts]
    assert all(u.decompress(a) == b for a, b in zip(z, parts))
    return len(d.as_bytes()) + sum(map(len, z))


def packed(X, e, widths):
    """what the package writes, repeats included; decoded and compared"""
    t = time.perf_counter()
    at = np.r_[0, np.cumsum(widths)].tolist()
    columns = [X[a:b] for a, b in zip(at[:-1], at[1:])]
    order, head, again, blobs, _, _ = _code(columns, e)
    X = [x for i in order for x in columns[i]]
    t = time.perf_counter() - t
    m = Model.frombytes(head)
    T = np.diff(e)
    rep = Repeats.frombytes(again, [x.dtype for x in X], T.tolist()) if again else None
    best = 9e9
    for _ in range(3):
        t0 = time.perf_counter()
        for i, b in enumerate(blobs):
            ys = m.decode(b, int(T[i]))
            for c in rep.where if rep else ():
                rep.restore(i, c, ys[c])
            if best == 9e9:
                assert all(y.tobytes() == x[e[i] : e[i + 1]].tobytes() for x, y in zip(X, ys)), "not bit-exact"
        if best != 9e9 or not blobs:
            best = min(best, time.perf_counter() - t0)
        else:
            best = 8e9
    raw = sum(x.nbytes for x in X)
    return dict(
        bytes=len(head) + len(again) + sum(len(b) + 4 for b in blobs),
        model=len(head),
        repeats=len(again),
        order=order,
        repeats_channels=len(rep.where) if rep else 0,
        all_s=round(t, 1),
        decode_MBps=round(raw / best / 1e6, 1),
    )


def ours(X, e, fit=None):
    """fit: indices of the blocks the model may see"""
    idx = list(range(len(e) - 1))
    t = time.perf_counter()
    if fit is None:
        m = train(X, e)
    else:
        m = train(
            [np.concatenate([x[e[i] : e[i + 1]] for i in fit]) for x in X],
            np.r_[0, np.cumsum([e[i + 1] - e[i] for i in fit])],
        )
    t_train = time.perf_counter() - t
    head = m.tobytes()
    m = Model.frombytes(head)
    blobs = []
    t = time.perf_counter()
    skip = 0
    for i in idx:
        xs = [x[e[i] : e[i + 1]] for x in X]
        if fit is not None and not m.fits(xs):
            blobs.append(None)
            skip += 1
            continue
        blobs.append(m.encode(xs))
    te = time.perf_counter() - t
    td = 9e9
    for _ in range(3):
        t = time.perf_counter()
        back = [None if b is None else m.decode(b, int(e[i + 1] - e[i])) for i, b in enumerate(blobs)]
        td = min(td, time.perf_counter() - t)
    for i, ys in enumerate(back):
        if ys is not None:
            assert all(y.tobytes() == x[e[i] : e[i + 1]].tobytes() for x, y in zip(X, ys)), "not bit-exact"
    raw = sum(x.nbytes for x in X)
    modes = {}
    for c in m.ch:
        k = (
            ("const", "table", "bits", "grid")[c.mode]
            + ("+move" if c.mv else "")
            + ("+carry" if c.carry else "")
            + ("+cross" if c.cross else "")
        )
        modes[k] = modes.get(k, 0) + 1
    r = dict(
        bytes=len(head) + sum(len(b) + 4 for b in blobs if b),
        model=len(head),
        train_s=round(t_train, 1),
        encode_MBps=round(raw / te / 1e6, 1),
        decode_MBps=round(raw / td / 1e6, 1),
        modes=modes,
    )
    if fit is not None:
        new = [i for i in idx if i not in set(fit)]
        r.update(new_blocks_bytes=sum(len(blobs[i]) + 4 for i in new if blobs[i]), refused_blocks=skip)
    return r


if __name__ == "__main__":
    data, name, out = sys.argv[1:4]
    G = groups(data, name)
    r = dict(
        cpu=cpu(), raw=sum(x.nbytes for X, _, _ in G for x in X), blocks=sum(len(e) - 1 for _, e, _ in G), groups=[]
    )
    for X, e, widths in G:
        g = dict(
            channels=len(X),
            rows=len(X[0]),
            blocks=len(e) - 1,
            ours=ours(X, e),
            packed=packed(X, e, widths),
            pcodec_shared=pcodec_shared(X, e),
            zstd_dict=zstd_dict(X, e),
        )
        if len(e) > 2:
            g["half"] = ours(X, e, list(range(0, len(e) - 1, 2)))
        r["groups"].append(g)
    tot = lambda f: sum(f(g) for g in r["groups"])
    r["without_repeats"] = tot(lambda g: g["ours"]["bytes"])
    r["ours"] = tot(lambda g: g["packed"]["bytes"])
    r["pcodec_shared"] = tot(lambda g: g["pcodec_shared"]["bytes"])
    r["zstd_dict"] = None if any(g["zstd_dict"] is None for g in r["groups"]) else tot(lambda g: g["zstd_dict"])
    json.dump(r, open(out, "w"), indent=1)
    g = r["groups"][0]
    print(
        f"SHARED {name:14s} raw {r['raw']:>9d} ours {r['ours']:>9d} pcodec-shared {r['pcodec_shared']:>9d} ({100 * (r['ours'] / r['pcodec_shared'] - 1):+.1f}%) zstd-dict {r['zstd_dict']} | model {g['ours']['model']} train {g['ours']['train_s']}s enc {g['ours']['encode_MBps']} dec {g['ours']['decode_MBps']} vs pco dec {g['pcodec_shared']['decode_MBps']} | half new {g.get('half', {}).get('new_blocks_bytes')} refused {g.get('half', {}).get('refused_blocks')} | {g['ours']['modes']}",
        flush=True,
    )
