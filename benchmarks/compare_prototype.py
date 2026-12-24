"""This package against the V3 prototype made with ChatGPT (archive mlcodec-robotics-v5.2, not part of this repository).

    python compare_prototype.py NAME OUT.json [gpt.json]      with the prototype's env.sh sourced and bench_cpu.py on PYTHONPATH

Same arrays (its own list of public LeRobot sets, pinned by revision and SHA-256), every episode readable alone, all shared
parts and indexes counted, every decode compared bit for bit. The prototype gets its smaller of two modes. Its result is
reused from gpt.json when given. V4 and V5 of the prototype have no smaller per-episode format: they add block formats for
short windows, which are larger, and formats for whole recordings.
"""

import io
import json
import sys
import time
import numpy as np
import auto
import data
import pack_all
from bench_shared import cpu, packed, pcodec_shared

if __name__ == "__main__":
    name, out = sys.argv[1:3]
    pack_all.sources()
    x, l, _ = data.load(name, "samples")
    a = data.MANIFEST[name].get("action_dim", len(x) // 2)
    e = np.r_[0, np.cumsum(l)]
    r = dict(
        name=name,
        cpu=cpu(),
        group=pack_all.sources()[name],
        repo=data.MANIFEST[name].get("repo_id", "lerobot/" + name),
        revision=data.MANIFEST[name]["revision"],
        channels=len(x),
        rows=x.shape[1],
        episodes=len(l),
        raw=x.nbytes,
    )
    if len(sys.argv) > 3:
        q = json.load(open(sys.argv[3]))["parts"][0]
        assert q["raw"] == x.nbytes and q["episodes"] == len(l)
        r["prototype"] = q["gpt"]
        r["pcodec_shared"] = q["pcodec_shared"]
    else:
        r["prototype"] = {}
        r["pcodec_shared"] = pcodec_shared([v.copy() for v in x], e)
        for compact in (False, True):
            t = time.perf_counter()
            blob, rep = auto.encode(x, l, action_channels=a, indexed=True, compact=compact, with_report=True)
            te = time.perf_counter() - t
            R = auto.Reader(io.BytesIO(blob))
            t = time.perf_counter()
            back = [R[i] for i in range(len(l))]
            td = time.perf_counter() - t
            assert all(y.tobytes() == x[:, e[i] : e[i + 1]].tobytes() for i, y in enumerate(back))
            r["prototype"]["compact" if compact else "fast"] = dict(
                bytes=len(blob),
                profile=rep["profile"],
                encode_s=round(te, 1),
                decode_MBps=round(x.nbytes / td / 1e6, 1),
            )
    r["ours"] = packed(
        [v.copy() for v in [*x[a:], *x[:a]]], e, [len(x) - a, a]
    )  # state first, as the datasets store them
    json.dump(r, open(out, "w"), indent=1)
    g = min(v["bytes"] for v in r["prototype"].values())
    o = r["ours"]["bytes"]
    print(
        f"FINAL {name:34s} {r['group']:12s} raw {x.nbytes:>8d} prototype {g:>8d} ours {o:>8d} ({100 * (o / g - 1):+.1f}%) pcodec {r['pcodec_shared']['bytes']:>8d} ({100 * (o / r['pcodec_shared']['bytes'] - 1):+.1f}%) model {r['ours']['model']}",
        flush=True,
    )
