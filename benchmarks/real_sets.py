"""What does `check` say about datasets that people published?    python real_sets.py COUNT [authors to leave out]
The newest-to-oldest list of the Hub for the tag LeRobot, robots so100/so101/koch/aloha, format 3, 10 to 200 episodes, data under 20 MB: the first COUNT that fit, one per author."""

import collections
import json
import sys
import time
import warnings

warnings.simplefilter("ignore")
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from mlcodec_robotics.quality import check

api = HfApi()
seen = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else set()
done = 0
tried = 0
why = collections.Counter()
t0 = time.time()
for d in api.list_datasets(filter="LeRobot", sort="last_modified", limit=3000):
    who = d.id.split("/")[0]
    if who in seen or who == "lerobot":
        continue
    tried += 1
    try:
        i = json.load(open(hf_hub_download(d.id, "meta/info.json", repo_type="dataset")))
        if (
            i.get("codebase_version") != "v3.0"
            or not 10 <= i["total_episodes"] <= 200
            or not any(
                k in str(i.get("robot_type")).lower() for k in ("so100", "so101", "so_1", "koch", "aloha", "so-1")
            )
        ):
            continue
        if (
            sum(
                f.size or 0
                for f in api.dataset_info(d.id, files_metadata=True).siblings
                if f.rfilename.startswith("data/")
            )
            > 20e6
        ):
            continue
        p = snapshot_download(
            d.id,
            repo_type="dataset",
            allow_patterns=["data/*", "meta/info.json"],
            revision=(sha := api.dataset_info(d.id).sha),
        )
        f = check(p, ["observation.state", "action"])
    except Exception as e:
        why[type(e).__name__ + " " + str(e)[:60]] += 1
        if time.time() - t0 > 900:
            break
        continue
    seen.add(who)
    done += 1
    print(
        f"SET {d.id} {sha[:8]} {i['total_episodes']} episodes {i['robot_type']}: {len(f)} findings",
        *(f"\n    {x}" for x in f[:12]),
        flush=True,
    )
    if done == int(sys.argv[1]) or time.time() - t0 > 900:
        break
print("tried", tried, why.most_common(3), f"{time.time() - t0:.0f}s")
