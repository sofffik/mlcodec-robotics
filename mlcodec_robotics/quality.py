"""Which episodes of a dataset look damaged, and why. Copyright (c) 2026 Sofia Budman.

    for f in check("my_dataset"): print(f)            # a folder in the LeRobot format, packed or not

An episode is compared only with the other episodes of the same dataset, so no limits have to be set for a robot. Ten signs:
  missing   values that are no numbers (nan, infinity)
  short     fewer than 8 rows: not compared any further
  idle      the robot hardly moves during the whole episode
  surprise  the compression model, trained on the whole set, needs far more or fewer bits for a sensor than its movement explains
            (noise, a sensor that updates too rarely, swapped channels)
  frozen    a sensor stands still while the channel that normally moves with it goes on, and then leaps or stays so to the end
            (a gripper that holds something stops too, but does not leap; the end of a joint's range is not counted)
  cut       a sensor stops sharply at the same highest or lowest value again and again, while the channel that normally moves with it goes further
            (a limit in the recording cut the tops off)
  spike     one sensor leaps
  turn      an angle leaps by a full turn (from pi to -pi, or 180 to -180 degrees) while the robot hardly moves: a model sees a huge step and an
            average of the two sides is wrong; use sine and cosine, or unwrap the angle
  jump      many sensors leap at once, as when frames were lost
  delay     commands and sensors are shifted in time against each other, unlike in the other episodes
A sign that more than one episode in twenty shows is a habit of that channel or of the dataset, not damage: one line says so, and only the strongest
are named.
A finding is a reason to look at the episode, not a proof: a rare but correct movement can look the same.
"""

import os
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import codec

LAGS = 15
LIMIT = {
    "idle": 20.0,
    "surprise": 8.0,
    "frozen": 8.0,
    "cut": 5.0,
    "spike": 8.0,
    "jump": 8.0,
    "delay": 3.0,
}  # 8 x .125 = at least one bit per value; set on so101 and so100, see benchmarks/bench_faults.py


class Finding(NamedTuple):
    episode: int
    kind: str
    column: str
    strength: float
    start: int
    text: str

    def __str__(s):
        return (f"episode {s.episode}: idle, {s.text}" if s.kind == "idle" and s.episode >= 0 else "") or (
            f"episode {s.episode}: " if s.episode >= 0 else "whole dataset: "
        ) + f"{s.kind}, {s.column}" + (f", row {s.start}" if s.start >= 0 else "") + (
            f" ({s.strength:.0f} times the usual spread)" if s.strength else ""
        ) + f": {s.text}"


def _z(x, floor):
    """distance from the median in robust standard deviations, along the first axis"""
    m = np.median(x, 0)
    return (x - m) / np.maximum(1.4826 * np.median(np.abs(x - m), 0), floor)


class Checker:
    """names: one name for each channel; episodes: list of arrays rows x channels, all of one dtype"""

    def __init__(self, episodes, names, groups):
        X = np.concatenate(episodes)
        self.names = names
        self.groups = np.asarray(groups)
        cut = np.r_[0, np.cumsum([len(e) for e in episodes])]
        self.episodes = episodes
        self.models = [self.fit(episodes[1::2]), self.fit(episodes[::2])]
        self.whole = None  # each half is judged by a model of the other half: a model gets used to damage it has seen
        D = np.diff(X.astype(np.float64), axis=0)
        D[cut[1:-1] - 1] = 0
        self.speed = np.abs(D).mean(0) + 1e-12
        Y = X - X.mean(0)
        s = Y.std(0) + 1e-12
        r = np.abs(Y.T @ Y / len(Y) / s / s[:, None])
        np.fill_diagonal(r, 0)
        r[self.groups[:, None] == self.groups] *= 0.5  # rather a command for a sensor than another joint
        self.partner = np.where(r.max(0) > 0.45, r.argmax(0), -1)
        self.r = r.max(0)
        self.lag = self.lags(episodes)
        ends = []  # ends of a joint's range: the extreme value of the set, reached in several episodes
        for f in (np.min, np.max):
            v = np.array([f(e, 0) for e in episodes])
            x = f(v, 0)
            ends.append(np.where((v == x).sum(0) > 1, x, np.nan))
        self.ends = ends
        self.span = np.ptp(X.astype(np.float64), axis=0)
        self.look = [self.features(e, i % 2) for i, e in enumerate(episodes)]

    def lags(self, episodes):
        """by how many rows each channel follows its partner"""
        out = np.zeros(len(self.partner), int)
        X = [e.astype(np.float64) for e in episodes[:40]]
        for c in np.flatnonzero(self.partner >= 0):
            best = -np.inf
            for k in range(-LAGS, LAGS + 1):
                t = 0.0
                for x in X:
                    if len(x) - abs(k) > 20:
                        u = x[max(0, k) : len(x) + min(0, k), c]
                        v = x[max(0, -k) : len(x) - max(0, k), self.partner[c]]
                        u, v = u - u.mean(), v - v.mean()
                        t += (u @ v) / (np.sqrt((u @ u) * (v @ v)) + 1e-9)
                if t > best + 1e-9:
                    best, out[c] = t, k
        return out

    @staticmethod
    def fit(episodes):
        x = [np.ascontiguousarray(c) for c in np.concatenate(episodes).T]
        cut = np.r_[0, np.cumsum([len(e) for e in episodes])].astype(np.int64)
        try:
            m = codec.train(x, cut)
        except IndexError:
            m = codec.train(x, cut, cross=False)
        cost = [
            None
            if c.mode == codec.CONST
            else np.log2(np.maximum(c.freq.sum(1, keepdims=True), 1)) - np.log2(np.maximum(c.freq, 1))
            for c in m.ch
        ]
        return (
            m,
            cost,
            np.median(Checker.price(m, cost, x), 0) + 9,
        )  # no value counts for more than 9 bits over the usual: one just outside the known range costs 38

    @staticmethod
    def price(m, cost, x):
        tok, ctx, raw = m.scan(x)
        out = np.zeros((len(x[0]), len(x)))
        for i, (c, h) in enumerate(zip(m.ch, cost)):
            if h is not None:
                out[:, i] = h[c.map[ctx[i]], tok[i]] + raw[i]
        return out

    def bits(self, e, model):
        """bits per value: rows x channels, 0 for constant channels"""
        m, cost, cap = model
        return np.minimum(self.price(m, cost, [np.ascontiguousarray(c) for c in e.T]), cap)

    def features(self, e, half=0):
        n, C = e.shape
        x = e.astype(np.float64)
        d = np.diff(x, axis=0) / self.speed
        a = np.abs(d)
        f = {}
        f["half"] = half
        f["turn"] = np.zeros(C, int)
        for turn in (2 * np.pi, 360.0):  # the angle was moving one way before the leap, and goes on after it
            s = np.diff(x, axis=0)
            real = s - turn * np.sign(s)
            before, leap, after = s[:-2], real[1:-1], s[2:]
            f["turn"] += (
                (np.abs(s[1:-1]) > 0.5 * turn)
                & (np.abs(leap) < 0.1 * turn)
                & (np.abs(before) < 0.1 * turn)
                & (np.abs(after) < 0.1 * turn)
                & (before * after > 0)
                & (before * leap >= 0)
                & (self.span <= 1.04 * turn)
            ).sum(0)
        try:
            f["bits"] = self.bits(e, self.models[half]).mean(0)
        except ValueError:  # a channel that never changes in the other half
            self.whole = self.whole or self.fit(self.episodes)
            try:
                f["bits"] = self.bits(e, self.whole).mean(0)
                f["half"] = 2
            except ValueError:
                f["bits"] = np.full(C, 99.0)
        f["move"] = np.log2(a.mean(0) + 0.01)
        f["way"] = a.mean()
        run = np.zeros(C)
        at = np.full(C, -1)  # how far the partner went during the longest stop
        for c in np.flatnonzero(self.groups == self.groups.min()):  # commands may stand still
            p = self.partner[c]
            still = np.r_[False, a[:, c] == 0, False]
            b = np.flatnonzero(still[1:] != still[:-1]).reshape(-1, 2)
            if len(b):
                net = np.array([np.ptp(x[i : j + 1, p]) / self.speed[p] if p >= 0 else j - i for i, j in b])
                v = x[b[:, 0], c]
                net[(v == self.ends[0][c]) | (v == self.ends[1][c])] = 0
                ends = b[:, 1] < n - 1
                net[ends] = np.minimum(net[ends], a[b[ends, 1], c])
                k = net.argmax()
                run[c], at[c] = net[k], b[k, 0]
        f["run"], f["run_at"] = np.log2(run + 4), at
        f["cut"], f["cut_at"] = self.cut_off(x, a)
        if n > 12:
            w = np.lib.stride_tricks.sliding_window_view(np.pad(d, ((3, 3), (0, 0)), mode="edge"), 7, axis=0)
            near = np.delete(w, 3, axis=2)
            mid = np.median(near, 2)
            gap = np.abs(d - mid) / (np.abs(near - mid[..., None]).mean(2) + 0.3)
            g = np.sort(gap, 1)[2:-2, -min(C, max(3, C // 3))]
            f["jump"], f["jump_at"] = np.log2(g.max() + 1), int(g.argmax()) + 2
            f["spike"], f["spike_at"] = np.log2(gap[2:-2].max(0) + 1), gap[2:-2].argmax(0) + 2
        else:
            f["jump"], f["jump_at"], f["spike"], f["spike_at"] = 0.0, -1, np.zeros(C), np.full(C, -1)
        s = np.zeros(2 * LAGS + 1)
        pairs = [
            (c, self.partner[c])
            for c in range(C)
            if self.partner[c] >= 0
            and self.groups[c] != self.groups[self.partner[c]]
            and self.groups[c] == self.groups.min()
            and self.r[c] > 0.8
        ]
        if n > 6 * LAGS:
            for c, p in pairs:
                u, v = (np.convolve(d[:, q], np.ones(5) / 5, "same") for q in (c, p))
                u = (u - u.mean()) / (u.std() + 1e-9)
                v = (v - v.mean()) / (v.std() + 1e-9)
                s += [
                    np.dot(u[max(0, k) : len(u) + min(0, k)], v[max(0, -k) : len(v) - max(0, k)]) / len(u)
                    for k in range(-LAGS, LAGS + 1)
                ]
        f["lag"] = float(s.argmax() - LAGS) if len(pairs) and s.max() > 0.3 * len(pairs) else np.nan
        return f

    def cut_off(self, x, a):
        """for each channel, at its own lowest or highest value: how sharply it stops there and for how long, how far the partner bulges out
        meanwhile, and how far the partner says the channel would have gone; and the row of the longest stop"""
        n, C = x.shape
        out = np.zeros((3, C))
        at = np.full(C, -1)
        for c in range(C):
            still = np.r_[False, a[:, c] == 0, False]
            b = np.flatnonzero(still[1:] != still[:-1]).reshape(-1, 2)
            if not len(b):
                continue
            p = self.partner[c]
            y = x[np.clip(np.arange(n) - self.lag[c], 0, n - 1), p] if p >= 0 else None
            guess = None
            low, high = x[:, c].min(), x[:, c].max()
            if y is not None and np.ptp(y) > 0:
                free = (x[:, c] > low) & (x[:, c] < high)
                if free.sum() <= 8 or np.ptp(y[free]) == 0:
                    free[:] = True
                k, m = np.polyfit(y[free], x[free, c], 1)
                guess = k * y + m
                usual = 2 * np.sqrt(
                    np.mean((guess - x[:, c])[free] ** 2)
                )  # a small constant offset must not add up over a long stop
            for side, v in ((-1, low), (1, high)):
                t = np.zeros(3)
                stops = b[x[b[:, 0], c] == v]
                for i, j in stops:  # rows i to j are equal
                    t[0] += (j - i) * min(a[i - 1, c] if i else 0.0, a[j, c] if j < n - 1 else 0.0, 2.0)
                    if guess is not None:
                        u = y[i : j + 1]
                        t[1] += np.abs(u - np.linspace(u[0], u[-1], len(u))).max() / self.speed[p]
                        t[2] += np.maximum(side * (guess[i : j + 1] - v) - usual, 0).sum() / self.speed[c]
                if t.sum() > out[:, c].sum():
                    at[c] = stops[np.argmax(stops[:, 1] - stops[:, 0]), 0]
                out[:, c] = np.maximum(out[:, c], t)
        return np.log2(out + 4), at

    def scores(self, look=None):
        """{sign: (strength for every episode, channel, row)}"""
        self.habits = {}
        L = self.look if look is None else look
        B, M, R = (np.array([f[k] for f in L]) for k in ("bits", "move", "run"))
        n = len(L)
        q = np.empty_like(B)
        half = np.array([f["half"] for f in L])
        for h in range(3):  # the models of the halves differ a little
            if (half == h).sum() > 3:
                B[half == h] -= np.median(B[half == h], 0)
        for c in range(B.shape[1]):  # what the movement explains is taken away
            m = M[:, c] - np.median(M[:, c])
            b = B[:, c] - np.median(B[:, c])
            i, j = np.triu_indices(min(n, 200), 1)
            dm = m[i] - m[j]
            ok = np.abs(dm) > 0.05
            k = np.median((b[i] - b[j])[ok] / dm[ok]) if ok.sum() > 10 else 0.0
            q[:, c] = b - k * m
        Z = np.abs(_z(q, 0.125))
        F = _z(R, 0.35)
        K = np.sort(_z(np.array([f["cut"] for f in L]), 0.35), axis=1)[:, 1]  # at least two of the three have to agree
        S = _z(np.array([f["spike"] for f in L]), 0.25)
        J = _z(np.array([f["jump"] for f in L]), 0.2)
        lag = np.array([f["lag"] for f in L])
        D = np.zeros(n)
        ok = np.isfinite(lag)
        if ok.sum() > 4:
            m = np.median(lag[ok])
            s = max(1.4826 * np.median(np.abs(lag[ok] - m)), 1.0)
            D[ok] = np.abs(lag[ok] - m) / s
        Z, F, K, S = (self._own(k, z) for k, z in (("surprise", Z), ("frozen", F), ("cut", K), ("spike", S)))
        c, k, h, v = Z.argmax(1), F.argmax(1), K.argmax(1), S.argmax(1)
        r = np.arange(n)
        self._lag = lag
        way = np.array([f["way"] for f in L])
        idle = np.minimum(np.median(way) / np.maximum(way, 1e-9), 999.0)
        return {
            "idle": (idle, np.full(n, -1), np.full(n, -1)),
            "surprise": (Z[r, c], c, np.full(n, -1)),
            "frozen": (F[r, k], k, np.array([f["run_at"][i] for f, i in zip(L, k)])),
            "cut": (K[r, h], h, np.array([f["cut_at"][i] for f, i in zip(L, h)])),
            "spike": (S[r, v], v, np.array([f["spike_at"][i] for f, i in zip(L, v)])),
            "jump": (J, np.full(n, -1), np.array([f["jump_at"] for f in L])),
            "delay": (D, np.full(n, -1), np.full(n, -1)),
        }

    def _own(self, kind, Z):
        """a channel where many episodes show the sign has a higher limit of its own, so that it does not hide the others"""
        q = np.quantile(Z, 0.95, axis=0)
        self.habits[kind] = [(int(c), int((Z[:, c] > LIMIT[kind]).sum())) for c in np.flatnonzero(q > LIMIT[kind])]
        return Z / np.where(q > LIMIT[kind], 2 * q / LIMIT[kind], 1)

    def limits(self, scores=None):
        return {k: max(LIMIT[k], float(np.quantile(z, 0.95))) for k, (z, _, _) in (scores or self.scores()).items()}

    def findings(self, ids):
        out = []
        S = self.scores()
        top = self.limits(S)
        for kind, h in self.habits.items():
            for c, n in h:
                out.append(
                    Finding(
                        -1,
                        kind,
                        self.names[c],
                        0.0,
                        -1,
                        f"{n} of {len(self.look)} episodes show this, so it looks like a habit of this channel",
                    )
                )
        turns = np.array([f["turn"] for f in self.look])
        for c in np.flatnonzero(turns.any(0)):
            i = np.flatnonzero(turns[:, c])
            out.append(
                Finding(
                    -1,
                    "turn",
                    self.names[c],
                    0.0,
                    -1,
                    f"the angle leaps by a full turn in {len(i)} of {len(turns)} episodes, {turns[:, c].sum()} times, first in episode {ids[i[0]]}; use sine and cosine or unwrap it before training",
                )
            )
        text = {
            "idle": "the robot hardly moves during the whole episode",
            "surprise": "unlike the same sensor in other episodes",
            "frozen": "stands still while its partner moves",
            "cut": "stops sharply at its highest or lowest value while its partner goes further, as if cut off",
            "spike": "leaps",
            "jump": "many sensors leap at once, frames may be missing",
        }
        for kind, (z, c, at) in S.items():
            many = int((z > LIMIT[kind]).sum())
            if top[kind] > LIMIT[kind]:
                out.append(
                    Finding(
                        -1,
                        kind,
                        "many episodes",
                        float(top[kind]),
                        -1,
                        f"{many} of {len(z)} episodes show this, so it looks like a habit of the dataset",
                    )
                )
            for i in np.flatnonzero(z > top[kind]):
                out.append(
                    Finding(
                        int(ids[i]),
                        kind,
                        self.names[c[i]] if c[i] >= 0 else "all sensors",
                        float(z[i]),
                        int(at[i]),
                        text.get(kind)
                        or f"commands lead by {self._lag[i]:+.0f} rows, usually {np.nanmedian(self._lag):+.0f}",
                    )
                )
        return sorted(out, key=lambda f: -f.strength / LIMIT.get(f.kind, 1))


def load(dataset_dir: str | os.PathLike, columns: list[str] | None = None):
    """(episodes, names, groups, ids) of the sensor and command columns: floating point, not times"""
    d = Path(dataset_dir)
    if (d / "mrob/numbers.mrob").exists():
        from .container import Reader

        with Reader(d / "mrob/numbers.mrob") as r:
            ids = list(r.episodes)
            x = r.load()
            cut = np.r_[0, np.cumsum([r.length(e) for e in ids])]
    else:
        from . import lerobot

        x = lerobot._load(d)[2]
        e = x["episode_index"]
        cut = np.r_[0, np.flatnonzero(np.diff(e)) + 1, len(e)]
        ids = e[cut[:-1]].tolist()
    use = columns or sorted(
        (k for k, v in x.items() if v.dtype.kind == "f" and k != "timestamp" and not k.startswith("next.")),
        key=lambda k: k.startswith("action"),
    )  # sensors first
    if not use:
        raise ValueError("no sensor columns")
    names, groups, parts = [], [], []
    for g, k in enumerate(use):
        v = x[k].reshape(len(x[k]), -1).astype(np.float64 if any(x[u].dtype == np.float64 for u in use) else np.float32)
        parts.append(v)
        names += [f"{k}[{i}]" for i in range(v.shape[1])]
        groups += [g] * v.shape[1]
    X = np.concatenate(parts, 1)
    return [X[a:b].copy() for a, b in zip(cut[:-1], cut[1:])], names, groups, ids


def check(dataset_dir: str | os.PathLike, columns: list[str] | None = None) -> list[Finding]:
    E, names, groups, ids = load(dataset_dir, columns)
    return examine(E, names, groups, ids)


def examine(E, names, groups, ids):
    """findings of `Checker`, after values that are no numbers and very short episodes were reported and taken out"""
    out = []
    E = [np.array(e) for e in E]
    usual = None
    for e, k in zip(E, ids):
        bad = ~np.isfinite(e)
        for c in np.flatnonzero(bad.any(0)):
            out.append(
                Finding(
                    int(k),
                    "missing",
                    names[c],
                    0.0,
                    int(bad[:, c].argmax()),
                    f"{bad[:, c].sum()} of {len(e)} values are no numbers",
                )
            )
            good = np.flatnonzero(~bad[:, c])
            if len(good):
                e[:, c] = e[
                    good[np.maximum(np.searchsorted(good, np.arange(len(e)), side="right") - 1, 0)], c
                ]  # the last number before
            else:
                if usual is None:
                    X = np.concatenate(E)
                    X = np.where(np.isfinite(X), X, 0)
                    usual = np.median(X, 0)
                e[:, c] = usual[c]
        if len(e) < 8:
            out.append(Finding(int(k), "short", "all sensors", 0.0, -1, f"only {len(e)} rows"))
    keep = [i for i, e in enumerate(E) if len(e) >= 8]
    if len(keep) < 8:
        raise ValueError(
            f"at least 8 episodes of 8 rows are needed to know what is usual, here {len(keep)}"
            + (f"; found so far: {'; '.join(map(str, out[:5]))}" if out else "")
        )
    return out + Checker([E[i] for i in keep], names, groups).findings([ids[i] for i in keep])
