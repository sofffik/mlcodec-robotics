"""python cut.py NAME [EPISODES_PER_TASK [TASKS [FRAMES]]]: the ten libero_object tasks out of lerobot/libero; videos are copied untouched, the numbers re-indexed"""

import glob
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from libero.libero import benchmark

src, out, per = "lib", sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
T = pd.read_parquet(src + "/meta/tasks.parquet")
names = [t.language for t in benchmark.get_benchmark_dict()["libero_object"]().tasks]
names = names[: int(sys.argv[3]) if len(sys.argv) > 3 else 10]
ids = [int(T.loc[n].task_index) for n in names]
D = pa.concat_tables([pq.read_table(f) for f in sorted(glob.glob(src + "/data/**/*.parquet", recursive=True))])
d = D.select(["episode_index", "task_index", "index"]).to_pandas()
assert (d["index"].to_numpy() == np.arange(len(d))).all()
g = d.groupby("episode_index").task_index.agg(["first", "nunique", "size"])
assert (g["nunique"] == 1).all()
eps = sorted(int(e) for t in ids for e in g.index[g["first"] == t][:per])
print(
    sys.argv[1],
    len(eps),
    "episodes",
    int(g.loc[eps, "size"].sum()),
    "frames",
    g.loc[eps].groupby("first")["size"].agg(["count", "mean", "max"]).round(0).to_dict(),
)
short = (
    int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
)  # only the first frames of an episode, for trying the scripts out
keep = D.filter(pc.and_(pc.is_in(D["episode_index"], pa.array(eps)), pc.less(D["frame_index"], short)))
new = {e: i for i, e in enumerate(eps)}
old = keep["episode_index"].to_numpy()
assert (np.diff(old) >= 0).all()
tasks = [names[ids.index(t)] for t in sorted(ids)]
tmap = {t: i for i, t in enumerate(sorted(ids))}


def put(t, k, v):
    i = t.schema.get_field_index(k)
    return t.set_column(i, t.schema.field(i), pa.array(v, t.schema.field(i).type))


keep = put(keep, "episode_index", np.array([new[e] for e in old]))
keep = put(keep, "index", np.arange(len(keep)))
keep = put(keep, "task_index", np.array([tmap[t] for t in keep["task_index"].to_numpy()]))
os.makedirs(out + "/data/chunk-000")
os.makedirs(out + "/meta/episodes/chunk-000")
pq.write_table(keep, out + "/data/chunk-000/file-000.parquet")
E = pq.read_table(src + "/meta/episodes/chunk-000/file-000.parquet")
assert E.num_rows == 1693
E = E.take(pa.array(eps))
assert E["episode_index"].to_pylist() == eps
n = np.array(E["length"].to_pylist())
assert (n == g.loc[eps, "size"].to_numpy()).all()
n = np.minimum(n, short)
end = np.cumsum(n)
for k, v in {
    "episode_index": np.arange(len(eps)),
    "dataset_from_index": end - n,
    "dataset_to_index": end,
    "length": n,
    "data/chunk_index": 0 * n,
    "data/file_index": 0 * n,
}.items():
    E = put(E, k, v)
pq.write_table(E, out + "/meta/episodes/chunk-000/file-000.parquet")
for cam in ("observation.images.image", "observation.images.image2"):
    for c, f in sorted(set(zip(E[f"videos/{cam}/chunk_index"].to_pylist(), E[f"videos/{cam}/file_index"].to_pylist()))):
        p = f"/videos/{cam}/chunk-{c:03d}/file-{f:03d}.mp4"
        os.makedirs(os.path.dirname(out + p), exist_ok=True)
        shutil.copy(src + p, out + p)
N = T.loc[tasks].copy()
N["task_index"] = range(len(N))
N.to_parquet(out + "/meta/tasks.parquet")
I = json.load(open(src + "/meta/info.json"))
I.update(total_episodes=len(eps), total_frames=len(keep), total_tasks=len(N), splits={"train": f"0:{len(eps)}"})
json.dump(I, open(out + "/meta/info.json", "w"), indent=4)
shutil.copy(
    src + "/meta/stats.json", out + "/meta/stats.json"
)  # the normalisation of the whole dataset, the same for every way of training
a, b = LeRobotDataset("a/lib", root=src), LeRobotDataset("a/cut", root=out)
for e in np.linspace(0, len(eps) - 1, 6).astype(int):
    i = int(end[e] - n[e] // 2)
    j = int(np.flatnonzero(d.episode_index.to_numpy() == eps[e])[0] + n[e] - n[e] // 2)
    x, y = a[j], b[i]
    assert x["task"] == y["task"] and all(
        (x[k] == y[k]).all()
        for k in ("observation.state", "action", "observation.images.image", "observation.images.image2")
    ), e
print("six frames compared with the source: equal")
json.dump({"episodes_of_lerobot_libero": eps}, open(out + "/cut.json", "w"))
