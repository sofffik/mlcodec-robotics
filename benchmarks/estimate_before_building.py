"""Size estimate for a shared model with independent episodes (entropy of the coded symbols + an estimate of the tables).
Not a codec: nothing is written or decoded here. Rivals (pcodec wrapped, zstd dictionary) are real bytes.
    python proto.py DATA NAME OUT"""

import sys
import json
import time
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from bench_cpu import load, BLOCK
from mlcodec_robotics._mlcodec import rules


def groups(data, name):
    """[(matrix rows x channels, episode edges)], one per value width and row count"""
    A, ids, info = load(data, name)
    if ids is None:
        by = {}
        for a in A:
            by.setdefault((a.dtype, len(a)), []).append(a)
        return [(np.concatenate(v, 1), np.r_[np.arange(0, k[1], BLOCK), k[1]]) for k, v in by.items()]
    e = np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(ids)]
    return [(np.concatenate(A, 1), e)]


def pco_shared(X, e, level=12):
    from pcodec import wrapped, ChunkConfig, PagingSpec

    n = 0
    lens = np.diff(e).tolist()
    for c in X.T:
        fc = wrapped.FileCompressor()
        n += len(fc.write_header())
        cc = fc.chunk_compressor(
            np.ascontiguousarray(c), ChunkConfig(compression_level=level, paging_spec=PagingSpec.exact_page_sizes(lens))
        )
        n += len(cc.write_meta()) + sum(len(cc.write_page(i)) for i in range(len(lens)))
    return n


def zstd_dict(X, e, size=112640):
    import zstandard as zs

    parts = [np.ascontiguousarray(X[s:t].T).tobytes() for s, t in zip(e[:-1], e[1:])]
    try:
        d = zs.train_dictionary(min(size, sum(map(len, parts)) // 20), parts)
    except zs.ZstdError:
        return None
    c = zs.ZstdCompressor(level=19, dict_data=d)
    return len(d.as_bytes()) + sum(len(c.compress(p)) for p in parts)


def bl(v):
    return np.where(v > 0, np.floor(np.log2(np.maximum(v, 1))).astype(int) + 1, 0)


def tokens(res):
    """zigzag -> token (values below 16 as they are, else bit length and two bits) and the count of raw bits"""
    z = np.where(res >= 0, 2.0 * res, -2.0 * res - 1)
    b = bl(z)
    top = np.floor(z / 2.0 ** np.maximum(b - 3, 0)).astype(int) & 3
    return np.where(z < 16, z, 16 + (b - 5) * 4 + top).astype(int), np.where(z < 16, 0, b - 3), z


def cost(tok, raw, ctx):
    """bits with one static table per context; every used table entry is charged 6 bits"""
    k = ctx.astype(np.int64) * 300 + tok
    u, n = np.unique(k, return_counts=True)
    tot = np.bincount(u // 300, weights=n)
    return raw.sum() - (n * np.log2(n / tot[u // 300])).sum() + 6 * len(u)


def best_ctx(tok, raw, z, zero, cross):
    b = bl(z)
    p1 = np.r_[0, b[:-1]]
    p2 = np.r_[0, 0, b[:-2]]
    p1[zero] = p2[zero] = 0
    m = np.minimum(p1 + p2, 30) // 2
    c = {"none": m * 0, "own": m}
    if cross is not None:
        c["cross"] = np.minimum(cross, 15)
        c["own+cross"] = np.minimum(m, 15) * 16 + np.minimum(cross, 15)
    r = {k: cost(tok, raw, v) for k, v in c.items()}
    k = min(r, key=r.get)
    return r[k], k


def fit(F, y, rng):
    """least absolute error by reweighting, on a sample"""
    i = rng.choice(len(y), min(len(y), 20000), replace=False)
    A, b = F[i], y[i]
    s = A.std(0) + 1e-30
    A = A / s
    w = np.ones(len(b))
    for _ in range(4):
        Aw = A * w[:, None]
        co = np.linalg.solve(Aw.T @ A + 1e-9 * len(b) * np.eye(A.shape[1]), Aw.T @ b)
        r = np.abs(b - A @ co)
        w = 1 / (r + np.median(r) * 0.1 + 1e-12)
    return co / s


def estimate(X, e, cross_channels):
    rng = np.random.default_rng(0)
    T, C = X.shape
    first = np.zeros(T, bool)
    first[e[:-1]] = True
    Xd = X.astype(np.float64)
    Xd[~np.isfinite(Xd)] = 0
    base = np.median(Xd, 0)
    lag = lambda c, k: np.where(age >= k, np.r_[np.full(k, base[c]), Xd[:-k, c]], base[c]) if k else Xd[:, c]
    age = np.arange(T) - np.repeat(e[:-1], np.diff(e))
    bits = 0
    head = 0
    prevb = None
    kinds = {}
    order = rng.permutation(T)[:4000]
    for c in range(C):
        v = X[:, c]
        o = rules._ordi(v)
        u = np.unique(o)
        y = Xd[:, c]
        if len(u) == 1:
            head += 12
            kinds["constant"] = kinds.get("constant", 0) + 1
            prevb = None
            continue
        vals = rules._unordi(u, v.dtype)
        table = len(rules.encode(vals)) if len(u) <= T // 4 else None
        rule = rules.detect(v) if table is None else None
        own = [lag(c, 1), lag(c, 2), lag(c, 3)]
        P = {"last": own[0], "line": 2 * own[0] - own[1]}
        F = np.stack([a - own[0] for a in own[1:]] + [np.ones(T)], 1)
        y1 = y - own[0]
        P["own fit"] = own[0] + F @ fit(F, y1, rng)
        if cross_channels and c:
            # best 6 earlier channels by correlation of what is left, with their value now, their last two and their difference to this one
            r = y - P["own fit"]
            G = Xd[:, :c] - np.stack([lag(j, 1) for j in range(c)], 1)
            rk = np.argsort(np.argsort(r[order]))
            cc = [
                abs(np.corrcoef(rk, np.argsort(np.argsort(G[order, j])))[0, 1]) if G[order, j].std() > 0 else 0
                for j in range(c)
            ]
            dl = [
                abs(np.corrcoef(r[order], (lag(j, 1) - own[0])[order])[0, 1])
                if (lag(j, 1) - own[0])[order].std() > 0
                else 0
                for j in range(c)
            ]
            pick = list(dict.fromkeys([*np.argsort(cc)[::-1][:4], *np.argsort(dl)[::-1][:3]]))
            Fc = np.stack(
                [a - own[0] for a in own[1:]]
                + [np.ones(T)]
                + [G[:, j] for j in pick]
                + [lag(j, 1) - own[0] for j in pick]
                + [lag(j, 2) - own[0] for j in pick],
                1,
            )
            P["cross fit"] = own[0] + Fc @ fit(Fc, y1, rng)
        best = None
        for pn, p in P.items():
            p = np.nan_to_num(p)
            D = {}
            if table is not None:
                q = np.searchsorted(vals.astype(np.float64), p)
                q = np.clip(q, 1, len(u) - 1)
                q -= (p - vals[q - 1].astype(float)) < (vals[q].astype(float) - p)
                D["table"] = (np.searchsorted(u, o) - q, 8 * table, 0)
            else:
                D["bits"] = ((o - rules._ordi(p.astype(v.dtype))).astype(np.float64), 0, 0)
                if rule is not None and rules._worth(rule, v.dtype.itemsize):
                    corr = rule["corr"]
                    cb = 8 * len(rules._code(corr, 1, 1)[1])
                    D["step"] = (rule["n"] - np.rint((p - rule["ref"]) / rule["step"]), 200, cb)
            for dn, (res, h, extra) in D.items():
                tok, raw, z = tokens(res.astype(np.float64))
                b, cn = best_ctx(tok, raw, z, first, prevb)
                if best is None or b + h + extra < best[0]:
                    best = (b + h + extra, h, f"{dn}/{pn}/{cn}", bl(z))
        bits += best[0] - best[1]
        head += best[1] / 8 + 40
        prevb = best[3]
        kinds[best[2]] = kinds.get(best[2], 0) + 1
    return round(bits / 8 + head + 4 * (len(e) - 1)), round(head), kinds


if __name__ == "__main__":
    data, name, out = sys.argv[1:]
    t = time.time()
    r = dict(raw=0, pco_shared=0, zstd_dict=0, own=0, cross=0)
    kinds = {}
    for X, e, _ in groups(data, name):
        r["raw"] += X.nbytes
        r["pco_shared"] += pco_shared(X, e)
        z = zstd_dict(X, e)
        r["zstd_dict"] = None if z is None or r["zstd_dict"] is None else r["zstd_dict"] + z
        if name == "grandtour" and X.shape[1] > 60:
            X = X[:, :0] if False else X
        a = estimate(X, e, False)
        b = estimate(X, e, True)
        r["own"] += a[0]
        r["cross"] += b[0]
        for k, v in b[2].items():
            kinds[k] = kinds.get(k, 0) + v
    r["kinds"] = dict(sorted(kinds.items(), key=lambda x: -x[1]))
    json.dump(r, open(out, "w"), indent=1)
    print(
        f"PROTO {name:14s} raw {r['raw']:>9d} pcodec-shared {r['pco_shared']:>9d} zstd-dict {r['zstd_dict']} | estimate own {r['own']:>9d} cross {r['cross']:>9d} ({100 * (r['cross'] / r['pco_shared'] - 1):+.1f}% vs pcodec-shared) {time.time() - t:.0f}s {list(r['kinds'].items())[:5]}",
        flush=True,
    )
