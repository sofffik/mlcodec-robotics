"""Is a policy trained in a faster way as good as LeRobot's own?

    python compare.py plain-7,plain-8 features-7,features-8 keys-7,keys-8      (folders of `lerobot-eval` with eval_info.json, two seeds or more for each way)

Two things are uncertain: which scenes were drawn, and how well a training turned out. The first part comes from 20,000 resamples of the scenes within each
task, scene by scene, because all policies start from the same ones. The second comes from the spread between the seeds of one way, pooled over all ways.
Both are added, and the interval uses Student's t with as many degrees of freedom as the pooled spread has. One seed alone gives no verdict (docs/PREDICTIONS.md)."""

import json
import sys
from pathlib import Path

import numpy as np

T = [
    12.706,
    4.303,
    3.182,
    2.776,
    2.571,
    2.447,
    2.365,
    2.306,
    2.262,
    2.228,
]  # Student's t, 97.5 %, for 1 to 10 degrees of freedom


def load(folder):
    """{task: successes in the order of the scenes}"""
    d = json.loads((Path(folder) / "eval_info.json").read_text())
    return {x["task_id"]: np.array(x["metrics"]["successes"], float) for x in d["per_task"]}


def compare(ways, n=20000, seed=0):
    """ways: {name: [successes of every seed]}, the first is the one to compare with -> [(name, rates, difference, half width of the interval)] in points"""
    first = next(iter(ways.values()))[0]
    for runs in ways.values():
        for x in runs:
            assert x.keys() == first.keys() and all(len(x[k]) == len(first[k]) for k in x), "not the same scenes"
    rates = {w: np.array([100 * np.concatenate(list(x.values())).mean() for x in runs]) for w, runs in ways.items()}
    free = sum(len(v) - 1 for v in rates.values())
    spread = (
        sum(((v - v.mean()) ** 2).sum() for v in rates.values()) / free if free else np.nan
    )  # variance between seeds
    mean = {w: {k: np.mean([x[k] for x in runs], 0) for k in first} for w, runs in ways.items()}
    base, *others = ways
    r = np.random.default_rng(seed)
    out = []
    for w in others:
        total = np.zeros(n)
        for k in first:
            d = mean[w][k] - mean[base][k]
            total += d[r.integers(len(d), size=(n, len(d)))].sum(1)
        scenes = np.var(100 * total / sum(map(len, first.values())))
        error = np.sqrt(scenes + spread * (1 / len(rates[w]) + 1 / len(rates[base])))
        out.append(
            (w, rates[w], rates[w].mean() - rates[base].mean(), T[min(free, 10) - 1] * error if free else np.nan)
        )
    return base, rates[base], np.sqrt(spread), out


if __name__ == "__main__":
    ways = {a.split(",")[0].rsplit("-", 1)[0].split("/")[-1]: [load(f) for f in a.split(",")] for a in sys.argv[1:]}
    show = lambda v: " / ".join(f"{x:.1f}" for x in v)
    base, own, spread, rows = compare(ways)
    print(f"spread between seeds of the same way: {spread:.1f} points (standard deviation, all ways together)\n")
    print("| Training | Success with each seed, % | Difference | 95 % interval | Verdict |\n|---|---:|---:|---:|---|")
    print(f"| {base} | {show(own)} | | | |")
    for w, v, d, h in rows:
        words = (["worse"] if d + h < 0 else []) + [f"not worse by more than {m} points" for m in (10, 5) if d - h > -m]
        if min(len(v), len(own)) < 2:  # one training may just have been lucky
            print(f"| {w} | {show(v)} | {d:+.1f} | - | no verdict (one seed) |")
        else:
            print(f"| {w} | {show(v)} | {d:+.1f} | {d - h:+.1f} to {d + h:+.1f} | {'; '.join(words) or 'no verdict'} |")
