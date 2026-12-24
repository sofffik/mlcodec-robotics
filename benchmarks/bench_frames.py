"""Camera frames that LeRobot sets keep as pictures: size without any loss, every codec's output decoded and compared.

    python bench_frames.py OUT.json [SET ...]        needs ffmpeg with x264, x265 and ffv1, pyarrow, pillow, huggingface_hub, dcx

For every camera column: the first two episodes, at most 100 frames and 30 million pixels of each (the pixel limit was added
when 1080p clips did not finish in time; no result of the sets it touches was known). Only that part of a file is fetched.
shipped   bytes of the pictures as they lie in the parquet file       webp   lossless WebP, one per frame
ffv1      each frame alone    x264, x265   lossless RGB, veryslow / medium, one group of pictures per episode
dcxv      planes G, B-G, R-G (modulo 256) as 4:4:4; "ep": one group of pictures per episode, "10", "1": a keyframe every 10 frames, every frame
Depth in 16-bit pictures: ffv1 gray16; dcx (its float32 depth coder, holds 16-bit integers exactly).
"""

import io
import json
import subprocess
import sys
import tempfile
import time
import numpy as np

SETS = {  # fixed before any result; chosen by origin (simulator, real camera, depth) and by having readable small parts
    "physical-intelligence/libero": "simulator",
    "lerobot/pusht_image": "simulator, 96 px",
    "lerobot/xarm_lift_medium_image": "simulator, 84 px",
    "lerobot/aloha_sim_insertion_human_image": "simulator",
    "lerobot/metaworld_mt50": "simulator",
    "NatashaYang/roboeval_lerobot_dataset": "simulator",
    "binhng/libero_spatial_lerobot_mask_depth": "simulator with depth",
    "Damin3927/SWEEP-Bench": "origin not checked",
    "lerobot/aloha_mobile_shrimp_image": "real robot",
    "lerobot/kitchen": "real camera",
    "lerobot/paris_street": "real camera",
    "lerobot/outdoor-depth": "real camera with depth",
    "kelvinzhaozg/digit3a_hardware_box_pickup_dataset_rgbd": "real robot with depth",
    "DerekLX/lerobot_derek_depth": "real robot with depth",
}


def frames(repo, most=100, episodes=2, only=""):
    """{column: [[encoded picture, ...] per episode]}, revision"""
    from huggingface_hub import HfApi, HfFileSystem
    import pyarrow.parquet as pq

    info = HfApi().dataset_info(repo, files_metadata=True)
    files = sorted(
        s.rfilename for s in info.siblings if s.rfilename.endswith(".parquet") and "meta/" not in s.rfilename
    )
    out = {}
    seen = {}
    for f in files[:episodes]:
        with HfFileSystem().open(f"datasets/{repo}@{info.sha}/{f}", block_size=1 << 22) as h:
            p = pq.ParquetFile(h)
            cols = [
                c.name
                for c in p.schema_arrow
                if str(c.type).startswith("struct") and "bytes" in str(c.type) and only in c.name
            ][:3]
            for g in range(p.num_row_groups):
                want = p.read_row_group(g, columns=["episode_index"])["episode_index"].to_numpy()
                if all(
                    seen.get(int(e), 0) >= most or (int(e) not in seen and len(seen) >= episodes)
                    for e in np.unique(want)
                ):
                    continue
                t = p.read_row_group(g, columns=cols)
                used = np.zeros(len(want), bool)
                for i, e in enumerate(want.tolist()):
                    if e not in seen and len(seen) >= episodes or seen.get(e, 0) >= most:
                        continue
                    seen[e] = seen.get(e, 0) + 1
                    used[i] = True
                for c in cols:
                    col = t[c].combine_chunks().field("bytes")
                    for i in np.flatnonzero(used):
                        out.setdefault(c, {}).setdefault(int(want[i]), []).append(col[int(i)].as_py())
                if len(seen) >= episodes and min(seen.values()) >= most:
                    return {c: list(v.values()) for c, v in out.items()}, info.sha
        if len(seen) >= episodes:
            break
    return {c: list(v.values()) for c, v in out.items()}, info.sha


def ff(eps, pix, args, ext="mkv"):
    total = 0
    te = td = 0
    for x in eps:
        n, h, w = x.shape[:3]
        with tempfile.TemporaryDirectory() as d:
            f = f"{d}/o.{ext}"
            t = time.perf_counter()
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    pix,
                    "-s",
                    f"{w}x{h}",
                    "-r",
                    "30",
                    "-i",
                    "-",
                    *args,
                    f,
                ],
                input=x.tobytes(),
                check=True,
            )
            te += time.perf_counter() - t
            t = time.perf_counter()
            y = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", f, "-f", "rawvideo", "-pix_fmt", pix, "-"],
                capture_output=True,
                check=True,
            ).stdout
            td += time.perf_counter() - t
            assert y == x.tobytes(), ("not lossless", args)
            q = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "packet=size", "-of", "csv=p=0", f],
                capture_output=True,
                text=True,
            ).stdout.replace(",", " ")
            total += sum(map(int, q.split()))  # without the container
    return dict(bytes=total, encode_s=round(te, 2), decode_s=round(td, 2))


def dcxv(eps, gop, version, slices):
    import dcx

    total = 0
    te = td = 0
    for x in eps:
        n, h, w = x.shape[:3]
        t = time.perf_counter()
        E = dcx.VideoEncoder(w, h, "yuv444p", gop=gop or n, slices=slices, version=version)
        G = x[..., 1]
        P = [
            E.encode(G[i], x[i, ..., 2] - G[i] + np.uint8(128), x[i, ..., 0] - G[i] + np.uint8(128))[0]
            for i in range(n)
        ]
        te += time.perf_counter() - t
        total += sum(map(len, P)) + 4 * n
        t = time.perf_counter()
        D = dcx.VideoDecoder(w, h, threads=1)
        y = np.empty_like(x)
        for i, p in enumerate(P):
            g, b, r = D.decode(p)
            y[i, ..., 1] = g
            y[i, ..., 2] = b + g + np.uint8(128)
            y[i, ..., 0] = r + g + np.uint8(128)
        td += time.perf_counter() - t
        assert y.tobytes() == x.tobytes()
    return dict(bytes=total, encode_s=round(te, 2), decode_s=round(td, 2))


def dcx_depth(eps):
    import dcx

    total = 0
    te = td = 0
    for x in eps:
        n, h, w = x.shape
        t = time.perf_counter()
        P = [dcx.encode_depth(f.astype(np.float32)) for f in x]
        te += time.perf_counter() - t
        total += sum(map(len, P)) + 4 * n
        t = time.perf_counter()
        y = np.stack([dcx.decode_depth(p, w, h) for p in P]).astype(x.dtype)
        td += time.perf_counter() - t
        assert y.tobytes() == x.tobytes()
    return dict(bytes=total, encode_s=round(te, 2), decode_s=round(td, 2))


def one(repo):
    from PIL import Image

    cams, sha = frames(repo)
    R = []
    first = Image.open(io.BytesIO(next(iter(cams.values()))[0][0])).size
    most = max(2, int(30e6 // (first[0] * first[1])))
    cams = {c: [e[:most] for e in v] for c, v in cams.items()}
    for c, eps in cams.items():
        kind = Image.open(io.BytesIO(eps[0][0]))
        t = time.perf_counter()
        X = [np.stack([np.asarray(Image.open(io.BytesIO(b))) for b in e]) for e in eps]
        tp = time.perf_counter() - t
        r = dict(
            set=repo,
            origin=SETS.get(repo),
            revision=sha,
            column=c,
            stored=kind.format,
            mode=kind.mode,
            size=list(X[0].shape[1:]),
            frames=[len(x) for x in X],
            raw=sum(x.nbytes for x in X),
            max=int(max(x.max() for x in X)),
        )
        r["codecs"] = K = {"shipped": dict(bytes=sum(len(b) for e in eps for b in e), decode_s=round(tp, 2))}
        if X[0].ndim == 4 and X[0].shape[-1] == 3 and X[0].dtype == np.uint8:
            t = time.perf_counter()
            n = 0
            for x in X:
                for f in x:
                    b = io.BytesIO()
                    Image.fromarray(f).save(b, "WEBP", lossless=True, quality=60, method=4)
                    n += b.tell()
            K["webp"] = dict(bytes=n, encode_s=round(time.perf_counter() - t, 2))
            K["ffv1"] = ff(
                X,
                "rgb24",
                ["-c:v", "ffv1", "-level", "3", "-coder", "1", "-context", "1", "-g", "1", "-pix_fmt", "gbrp"],
            )
            K["x264"] = ff(
                X, "rgb24", ["-c:v", "libx264rgb", "-qp", "0", "-preset", "veryslow", "-g", "1000", "-pix_fmt", "rgb24"]
            )
            K["x265"] = ff(
                X,
                "rgb24",
                [
                    "-c:v",
                    "libx265",
                    "-preset",
                    "medium",
                    "-x265-params",
                    "lossless=1:keyint=1000:log-level=none",
                    "-pix_fmt",
                    "gbrp",
                ],
            )
            s = 1 if X[0].shape[1] < 200 else 4
            for v in (2, 3):
                K[f"dcxv{v} ep"] = dcxv(X, 0, v, s)
            for g in (10, 1):
                K[f"dcxv3 {g}"] = dcxv(X, g, 3, s)
        else:
            Y = [x if x.ndim == 3 else x[..., 0] for x in X]
            if Y[0].dtype != np.uint8:
                Y = [y.astype(np.uint16) for y in Y]
                K["ffv1"] = ff(
                    Y, "gray16le", ["-c:v", "ffv1", "-level", "3", "-coder", "1", "-context", "1", "-g", "1"]
                )
            else:
                K["ffv1"] = ff(Y, "gray", ["-c:v", "ffv1", "-level", "3", "-coder", "1", "-context", "1", "-g", "1"])
            K["dcx"] = dcx_depth(Y)
        s = K["shipped"]["bytes"]
        print(
            f"FRAMES {repo.split('/')[1][:34]:34s} {c.split('.')[-1][:18]:18s} {kind.format} {kind.mode} {X[0].shape[1:]} n={r['frames']} max={r['max']} shipped {s} | "
            + "  ".join(f"{k} {100 * v['bytes'] / s:.1f}%" for k, v in K.items() if k != "shipped")
            + " | dec s "
            + " ".join(f"{k}:{v.get('decode_s')}" for k, v in K.items()),
            flush=True,
        )
        R.append(r)
    return R


if __name__ == "__main__":
    out = []
    for s in sys.argv[2:] or SETS:
        try:
            out += one(s)
        except Exception as e:
            print("FAILED", s, type(e).__name__, str(e)[:300], flush=True)
            out.append(dict(set=s, error=f"{type(e).__name__}: {e}"[:300]))
        json.dump(out, open(sys.argv[1], "w"), indent=1)
