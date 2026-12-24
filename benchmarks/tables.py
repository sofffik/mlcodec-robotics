"""The size table of benchmarks/README.md from the raw results in results/shared and results/rival_sizes.     python tables.py"""

import glob
import json
import os

here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
A = os.path.join(here, "rival_sizes")
J = lambda *p: json.load(open(os.path.join(*p), encoding="utf8"))
n = lambda v: f"{v:,}"
print(
    "| Dataset | Raw | As shipped (Parquet) | This package | Best rival, each block alone | Rival | Difference |\n|---|---:|---:|---:|---:|---|---:|"
)
for k in (
    "pusht",
    "so101",
    "so100",
    "aloha_coffee",
    "transfer_cube",
    "bridge",
    "berkeley_ur5",
    "droid",
    "g1_humanoid",
    "reassemble",
    "grandtour",
    "robomimic_can",
):
    s = J(here, "shared", k + ".json")
    z = J(A, f"size_{k}.json")
    t = J(A, f"tools_{k}.json")
    r = {"pcodec, shared model": s["pcodec_shared"]}
    if s["zstd_dict"]:
        r["zstd 19 + dictionary"] = s["zstd_dict"]
    r.update({a: b for a, b in z["size"]["episode"].items() if a != "raw" and not a.startswith("mlcodec")})
    r.update({"OpenZL " + a: b for a, b in t["openzl"]["episode"].items() if a in ("default", "level 9", "trained")})
    if "episode" in t.get("alp", {}):
        r["ALP"] = t["alp"]["episode"]["bytes"]
    w = min((b, a) for a, b in r.items() if b)
    f = z["info"].get("shipped_bytes")
    assert z["info"]["raw_bytes"] == s["raw"], k
    print(
        f"| {k} | {n(s['raw'])} | {n(f) if f else '-'} | {n(s['ours'])} | {n(w[0])} | {w[1]} | {100 * (s['ours'] / w[0] - 1):+.1f} % |"
    )
print("\n| Dataset | Prototype (V3) | This package | Difference | pcodec, shared model |\n|---|---:|---:|---:|---:|")
R = [json.load(open(f)) for f in glob.glob(os.path.join(here, "prototype", "*.json"))]
g = lambda r: min(v["bytes"] for v in r["prototype"].values())
for r in sorted(R, key=lambda r: r["ours"]["bytes"] / g(r)):
    print(
        f"| {r['name']} | {n(g(r))} | {n(r['ours']['bytes'])} | {100 * (r['ours']['bytes'] / g(r) - 1):+.1f} % | {n(r['pcodec_shared']['bytes'])} |"
    )
print(
    "\nsmaller than the prototype on",
    sum(r["ours"]["bytes"] < g(r) for r in R),
    "of",
    len(R),
    "| smaller than pcodec on",
    sum(r["ours"]["bytes"] < r["pcodec_shared"]["bytes"] for r in R),
)
if os.path.isdir(os.path.join(here, "frames")):
    C = ["webp", "ffv1", "x264", "x265", "dcx", "dcxv2 ep", "dcxv3 ep", "dcxv3 10", "dcxv3 1"]
    print("\n| Dataset, camera | Size | PNG as shipped | " + " | ".join(C) + " |\n|---|---|---:|" + "---:|" * len(C))
    for f in sorted(glob.glob(os.path.join(here, "frames", "*.json"))):
        for r in json.load(open(f)):
            if "error" in r:
                print("|", r["set"], "| failed:", r["error"][:80], "|")
                continue
            s = r["codecs"]["shipped"]["bytes"]
            print(
                f"| {r['set'].split('/')[1]}, {r['column'].split('.')[-1]} | {'x'.join(map(str, r['size']))} {r['stored']} | {n(s)} | "
                + " | ".join(f"{100 * r['codecs'][c]['bytes'] / s:.1f} %" if c in r["codecs"] else "-" for c in C)
                + " |"
            )
