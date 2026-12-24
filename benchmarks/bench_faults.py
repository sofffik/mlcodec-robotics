"""Which damaged episodes are found?    [ONLY=clipped] python bench_faults.py REPEATS REPO...
Two episodes of a set are damaged in the same way, everything is trained again on the damaged set, as a user would do it, and the findings are read.
`found`: damaged episodes that are named. `others named`: untouched episodes that are named although they were not named in the untouched set.
Compared: hand-written rules and an isolation forest on hand-made numbers, our own baselines; they are given the answer to "how many": found means
to be among the two strongest episodes. Tuned on so101 and so100 only."""

import os
import sys
import time
import warnings

warnings.simplefilter("ignore")
import numpy as np
from huggingface_hub import snapshot_download
from mlcodec_robotics.quality import Checker, load


def rules(e):
    d = np.abs(np.diff(e.astype(np.float64), axis=0))
    s = d == 0
    return np.c_[
        d.max(0),
        s.mean(0),
        d.mean(0),
        np.abs(np.diff(e, 2, axis=0)).max(0),
        e.min(0),
        e.max(0),
        [max((len(r) for r in "".join("x" if q else " " for q in c).split()), default=0) for c in s.T],
    ]


def frozen(e, r, m):
    k = r.choice(m)
    n = len(e) // 4
    a = r.integers(len(e) - n)
    e[a : a + n, k] = e[a, k]
    return e


def dropped(e, r, m):
    a = r.integers(5, len(e) - 15)
    return np.delete(e, np.s_[a : a + 8], 0)


def shifted(e, r, m):
    w = W[0]
    e[8:, w:] = e[:-8, w:].copy()
    e[:8, w:] = e[8, w:]
    return e


def swapped(e, r, m):
    i, j = r.choice([c for c in m if c < W[0]], 2, replace=False)
    e[:, [i, j]] = e[:, [j, i]]
    return e


def sticky(e, r, m):
    k = r.choice(m)
    q = np.arange(len(e))
    e[:, k] = e[q - q % 3, k]
    return e


def clipped(e, r, m):
    k = r.choice(m)
    c = np.quantile(e[:, k], 0.8)
    e[:, k] = np.minimum(e[:, k], c)
    return e


def noisy(e, r, m):
    k = r.choice(m)
    e[:, k] += r.normal(0, 0.5 * np.abs(np.diff(e[:, k])).mean() + 1e-6, len(e)).astype(e.dtype)
    return e


W = [0]  # sensors come first, then commands
FAULTS = (frozen, dropped, shifted, swapped, sticky, clipped, noisy)
if __name__ == "__main__":
    from sklearn.ensemble import IsolationForest

    N = int(sys.argv[1])
    for repo in sys.argv[2:]:
        t = time.time()
        d = snapshot_download(repo, repo_type="dataset", allow_patterns=["data/*", "meta/*"])
        E, names, groups, ids = load(d, ["observation.state", "action"])
        E = [e for e in E[:80] if len(e) >= 8]  # as `check` does
        n = len(E)
        W[0] = groups.count(0)
        r = np.random.default_rng(1)
        name = lambda X: {f.episode for f in Checker(X, names, groups).findings(range(n))} - {-1}
        before = Checker(E, names, groups).findings(range(n))
        base = {f.episode for f in before} - {-1}
        print(
            "  signs of the untouched set:",
            sorted((f.episode, f.kind, f.column) for f in before if f.episode >= 0),
            flush=True,
        )
        speed = np.abs(np.diff(np.concatenate(E).astype(np.float64), axis=0)).mean(0)
        print(
            f"{repo} {n} episodes, {len(names)} channels; untouched: {len(base)} named {sorted(base)[:12]} {time.time() - t:.0f}s",
            flush=True,
        )
        R = np.array([rules(e) for e in E])
        pool = [i for i in range(n) if len(E[i]) >= 40 and i not in base]
        for f in [f for f in FAULTS if f.__name__ in os.environ.get("ONLY", f.__name__)]:
            hit = np.zeros(4)
            for _ in range(N):
                X = list(E)
                q = R.copy()
                bad = [int(i) for i in r.choice(pool, 2, replace=False)]
                for i in bad:
                    m = np.flatnonzero(np.abs(np.diff(E[i], axis=0)).mean(0) > 0.2 * speed)
                    m = m if len([c for c in m if c < W[0]]) > 1 else np.arange(E[i].shape[1])
                    X[i] = f(E[i].copy(), r, m)
                    q[i] = rules(X[i])
                g = name(X)
                z = (
                    (
                        np.abs(q - np.median(q, 0))
                        / (1.4826 * np.median(np.abs(q - np.median(q, 0)), 0) + 1e-9 + 0.01 * np.abs(np.median(q, 0)))
                    )
                    .reshape(n, -1)
                    .max(1)
                )
                F = q.reshape(n, -1)
                s = -IsolationForest(n_estimators=50, random_state=0).fit(F).score_samples(F)
                hit += [
                    len(g & set(bad)),
                    len(g - set(bad) - base),
                    len(set(np.argsort(-z)[:2]) & set(bad)),
                    len(set(np.argsort(-s)[:2]) & set(bad)),
                ]
            print(
                f"  {f.__name__:8s} found {hit[0]:3.0f} of {2 * N}, others named {hit[1] / N:.1f} of {n - 2} | rules {hit[2]:3.0f}, isolation forest {hit[3]:3.0f}   {time.time() - t:.0f}s",
                flush=True,
            )
