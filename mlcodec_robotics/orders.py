"""Which column should be coded first? A later column can be predicted from an earlier one, not the other way round.

A robot follows its commands, so the state is easy to predict from the actions, and the actions are harder to predict from the state.
Datasets store the two in either order. Here every column is predicted from its own past, alone and with the help of each other
column, by least squares on one half of the episodes and measured on the other half; the order that saves most is proposed. Whether
the file really gets smaller is for the caller to try.

Copyright (c) 2026 Sofia Budman.
"""

from itertools import permutations

import numpy as np

from . import codec

ROWS, MOST = 12000, 12
OWN, OTHER = (1, 2, 3), (0, 1, 2, 4, 8)


def _lagged(xs, lags, start, rows):
    return np.stack([x[np.maximum(rows - k, start)] for x in xs for k in lags], 1)


def _gains(columns, edges):
    """gain[a, b]: bits a row that column b saves when column a is known, or None when there is nothing to choose"""
    rng = np.random.default_rng(0)
    pick = rng.permutation(len(edges) - 1)
    pick = pick[: max(2, int(np.searchsorted(np.cumsum(np.diff(edges)[pick]), ROWS)) + 1)]
    rows = np.concatenate([np.arange(edges[i], min(edges[i + 1], edges[i] + ROWS)) for i in pick])
    start = np.repeat(edges[pick], np.minimum(np.diff(edges)[pick], ROWS))
    half = np.repeat(np.arange(len(pick)) % 2 == 0, np.minimum(np.diff(edges)[pick], ROWS))
    if half.all() or min(half.sum(), (~half).sum()) < 200:
        return None
    live = [[x for x in col if len(np.unique(x[rows])) > 8] for col in columns]
    vals = [[codec._clean(x) for x in col] for col in live]
    side = [_lagged(v, OTHER, start, rows) if v else None for v in vals]
    k = len(columns)
    gain = np.zeros((k, k))
    one = np.ones((len(rows), 1))

    def cost(v, step, extra):
        own = _lagged([v], OWN, start, rows)
        f = np.concatenate([own, one] if extra is None else [own, one, extra], 1)
        f = f / (np.abs(f).max(0) + 1e-300)
        w = np.linalg.lstsq(f[half], v[rows][half], rcond=1e-10)[0]
        return np.log2(1 + np.abs(v[rows][~half] - f[~half] @ w) / step).mean()

    for b in range(k):
        for v in vals[b]:
            step = np.quantile(np.diff(np.unique(v[rows])), 0.1)  # of the sensor, or about the rounding of the numbers
            alone = cost(v, step, None)
            for a in range(k):
                if a != b and side[a] is not None and 2 * side[a].shape[1] < half.sum():
                    gain[a, b] += max(0.0, alone - cost(v, step, side[a]))
    return gain


def find(columns, edges):
    """`columns`: list of lists of channels. The proposed order as a list of column numbers, or None to leave it as it is."""
    edges = np.asarray(edges, np.int64)
    float_ = [
        i
        for i, c in enumerate(columns)
        if c[0].dtype.kind == "f" and any(x[0] != x[-1] or np.ptp(codec._clean(x)) for x in c)
    ]
    if not 2 <= len(float_) <= MOST or len(edges) < 3:
        return None
    gain = _gains([columns[i] for i in float_], edges)
    if gain is None:
        return None
    k = len(float_)
    total = lambda p: sum(gain[p[i], p[j]] for i in range(k) for j in range(i + 1, k))
    if k <= 7:
        best = max(permutations(range(k)), key=total)
    else:
        best = tuple(np.argsort(-(gain.sum(1) - gain.sum(0)), kind="stable").tolist())
    if total(best) <= 1.01 * total(tuple(range(k))):
        return None
    order = list(range(len(columns)))
    for place, i in zip(float_, best):
        order[place] = float_[i]
    return order
