"""How much of a public LeRobot dataset is numbers, video, pictures?    python share_of_numbers.py COUNT OUT.json
The most downloaded datasets with the tag LeRobot, at most three per author; sizes from the file list of the Hub, nothing is downloaded but meta/info.json."""

import collections
import concurrent.futures as cf
import json
import sys
import warnings

warnings.simplefilter("ignore")
import numpy as np
from huggingface_hub import HfApi, hf_hub_url, get_session

api = HfApi()
per = collections.Counter()
pick = []
for d in api.list_datasets(filter="LeRobot", sort="downloads", limit=1500):
    a = d.id.split("/")[0]
    if per[a] < 3:
        per[a] += 1
        pick.append(d.id)
    if len(pick) >= int(sys.argv[1]):
        break


def one(i):
    try:
        f = {s.rfilename: s.size or 0 for s in api.dataset_info(i, files_metadata=True, timeout=20).siblings}
        info = get_session().get(hf_hub_url(i, "meta/info.json", repo_type="dataset"), timeout=20).json()
        kinds = {v.get("dtype") for v in info["features"].values()}
        data = sum(s for k, s in f.items() if k.endswith(".parquet") and "data/" in k)
        video = sum(s for k, s in f.items() if k.endswith((".mp4", ".mkv")))
        return (
            dict(set=i, data=data, video=video, all=sum(f.values()), pictures_in_data="image" in kinds)
            if data
            else None
        )
    except Exception as e:
        return dict(set=i, error=type(e).__name__)


with cf.ThreadPoolExecutor(8) as ex:
    R = [r for r in ex.map(one, pick) if r]
json.dump(R, open(sys.argv[2], "w", newline="\n"), indent=1)
G = [r for r in R if "error" not in r]
V = [r for r in G if r["video"] and not r["pictures_in_data"]]
print(
    len(pick),
    "asked,",
    len(G),
    "read;",
    len(V),
    "with video,",
    sum(r["pictures_in_data"] for r in G),
    "with pictures in parquet,",
    sum(not r["video"] and not r["pictures_in_data"] for r in G),
    "without either",
)
s = np.array([r["data"] / (r["data"] + r["video"]) for r in V]) * 100
print(
    "numbers, %% of the bytes of sets with video: median %.1f, quarter to three quarters %.1f to %.1f"
    % (np.median(s), *np.quantile(s, [0.25, 0.75]))
)
print(collections.Counter(r["error"] for r in R if "error" in r))
