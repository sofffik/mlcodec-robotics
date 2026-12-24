"""The same damage, written into real dataset folders, given to trajlens 0.4.0, lerobot-quality-gates 0.1.7 and this package.    python bench_rivals.py REPO WORK [recorded]
trajlens 0.4.0 calls the untouched set FAIL: it averages all joints into one number and compares that with the mean of the first joint; so its verdict there
counts only when more things disagree than before.
A tool finds the damage when its report on the damaged folder differs from its report on the untouched one and names the damaged episode or a new problem.
Dropped rows are taken out of the parquet file and the row counts of the meta files stay, as they would after a loss while copying; the variant
"dropped, renumbered" repairs indices, times and nothing else.
Without `recorded` the file was damaged after its statistics were written. With it the damage happened while recording: the statistics, lengths and
indices in meta/ are those of the damaged data."""

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import warnings

warnings.simplefilter("ignore")
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
import bench_faults as B
from mlcodec_robotics.quality import check

repo, work = sys.argv[1:3]
recorded = sys.argv[3:] == ["recorded"]
src = f"{work}/rival_src{int(recorded)}"
shutil.rmtree(src, ignore_errors=True)
snapshot_download(repo, repo_type="dataset", local_dir=src, allow_patterns=["data/*", "meta/*"])
# the cameras are taken out of the description: trajlens needs over a minute for the videos of one run, and no damage here touches them
i = json.load(open(src + "/meta/info.json"))
i["features"] = {k: v for k, v in i["features"].items() if v["dtype"] != "video"}
i["video_path"] = None
os.remove(src + "/meta/info.json")
json.dump(i, open(src + "/meta/info.json", "w"))
P = sorted(glob.glob(src + "/data/*/*.parquet"))
assert len(P) == 1


def run(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return re.sub(r"\x1b\[[0-9;]*m", "", p.stdout + p.stderr)


clean = lambda s: (
    {re.sub(r"\s+", " ", re.sub(r"[│┃╭╮╰╯─━]+|rival_\w+|\d+\.\d+ ?s\b", " ", l)).strip() for l in s.split("\n")} - {""}
)
checks = lambda s: {
    m.group(0) + (m2.group(0) if (m2 := re.search(r"\d+ issue", s[m.end() : m.end() + 300])) else "")
    for m in re.finditer(r"(FAIL|WARN|ERROR)\s+[A-Z]+\.[A-Z_]+", s)
}  # trajlens: which checks complain, about how many things
tools = {
    "trajlens": lambda d: checks(run(f"trajlens lint {d}")),
    "quality-gates": lambda d: clean(run(f"lerobot-quality-gates check {d}")),
    "package": lambda d: {str(f) for f in check(d, ["observation.state", "action"])},
}
only = os.environ.get("ONLY")
tools = {k: v for k, v in tools.items() if not only or k == only}
base = {k: f(src) for k, f in tools.items()}
for k, v in base.items():
    print("UNTOUCHED", k, len(v), "lines |", " || ".join(sorted(v))[:700], flush=True)


def restate(d, u):
    """statistics, lengths and row numbers in meta/ as LeRobot would have written them for the table u"""
    i = u["episode_index"].to_numpy()
    n = np.bincount(i)
    end = np.cumsum(n)
    st = lambda x: {"min": x.min(0), "max": x.max(0), "mean": x.mean(0), "std": x.std(0), "count": np.array([len(x)])}
    X = {
        c: np.stack(u[c].to_pylist()).astype(np.float64).reshape(len(i), -1)
        for c in ("observation.state", "action", "timestamp", "frame_index", "index")
    }
    p = d + "/meta/stats.json"
    S = json.load(open(p))
    os.remove(p)
    for c, x in X.items():
        S[c].update({k: v.tolist() for k, v in st(x).items()})
    json.dump(S, open(p, "w"))
    p = d + "/meta/info.json"
    S = json.load(open(p))
    S["total_frames"] = len(i)
    os.remove(p)
    json.dump(S, open(p, "w"))
    (p,) = glob.glob(d + "/meta/episodes/*/*.parquet")
    e = pq.read_table(p)
    os.remove(p)
    ep = e["episode_index"].to_numpy()

    def put(c, v):
        nonlocal e
        if c in e.column_names:
            e = e.set_column(e.column_names.index(c), e.schema.field(c), pa.array(v, type=e.schema.field(c).type))

    put("length", [int(n[k]) for k in ep])
    put("dataset_from_index", [int(end[k] - n[k]) for k in ep])
    put("dataset_to_index", [int(end[k]) for k in ep])
    for c, x in X.items():
        s = [st(x[end[k] - n[k] : end[k]]) for k in ep]
        for k in s[0]:
            ty = e.schema.field(f"stats/{c}/{k}").type if f"stats/{c}/{k}" in e.column_names else pa.float64()
            put(
                f"stats/{c}/{k}",
                [
                    (np.asarray(q[k]).astype(np.int64) if pa.types.is_integer(ty.value_type) else q[k]).tolist()
                    for q in s
                ],
            )
    pq.write_table(e, p)


t = pq.read_table(P[0])
ids = t["episode_index"].to_numpy()
r = np.random.default_rng(5)
W = len(t["observation.state"][0])
B.W[0] = W
SP = np.abs(
    np.diff(
        np.concatenate([np.stack(t[c].to_pylist()) for c in ("observation.state", "action")], 1).astype(np.float64),
        axis=0,
    )
).mean(0)
if recorded:
    restate(src, t)
    base["trajlens"] = tools["trajlens"](src)
    print(
        "statistics rewritten for the untouched data; trajlens then:",
        [q for q in base["trajlens"] if "FAIL" in q or "WARN" in q][:6],
        flush=True,
    )
for f in (*(f for f in B.FAULTS if not (recorded and f is B.dropped)), "dropped, renumbered"):
    name = f if isinstance(f, str) else f.__name__
    got = {k: 0 for k in tools}
    N = 3 if recorded else 4
    show = {}
    for _ in range(N):
        ep = int(r.integers(ids.max() + 1))
        at = np.flatnonzero(ids == ep)
        e = np.concatenate([np.stack(t[c].take(at).to_pylist()) for c in ("observation.state", "action")], 1).astype(
            np.float32
        )
        sp = np.abs(np.diff(e, axis=0)).mean(0)
        m = np.flatnonzero(sp > 0.2 * SP)
        d = f"{work}/rival_x{int(recorded)}"
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(src, d, copy_function=os.link, ignore=shutil.ignore_patterns(".cache"))
        u = t
        if name.startswith("dropped"):
            a = int(r.integers(5, len(e) - 15))
            keep = np.delete(np.arange(len(t)), np.s_[at[0] + a : at[0] + a + 8])
            u = t.take(keep)
            if "renumbered" in name:
                i = u["episode_index"].to_numpy()
                k = np.concatenate([np.arange(c) for c in np.bincount(i)])
                fps = json.load(open(src + "/meta/info.json"))["fps"]
                for c, v in (
                    ("frame_index", k),
                    ("timestamp", (k / fps).astype(np.float32)),
                    ("index", np.arange(len(k))),
                ):
                    u = u.set_column(
                        u.column_names.index(c), u.schema.field(c), pa.array(v).cast(u.schema.field(c).type)
                    )
        else:
            y = f(e.copy(), r, m)
            for c, z in (("observation.state", y[:, :W]), ("action", y[:, W:])):
                x = np.stack(t[c].to_pylist()).astype(np.float32)
                x[at] = z
                ty = t.schema.field(c).type
                u = u.set_column(u.column_names.index(c), t.schema.field(c), pa.array(list(x), type=ty))
        os.remove(d + P[0][len(src) :])
        pq.write_table(u, d + P[0][len(src) :])
        if recorded:
            restate(d, u)
        for k, g in tools.items():
            new = {q for q in g(d) - base[k] if k != "package" or q.startswith(f"episode {ep}:")}
            if new:
                got[k] += 1
                show[k] = sorted(new)[0][:150]
    print(f"{name:20s}", {k: f"{v} of {N}" for k, v in got.items()}, show, flush=True)
