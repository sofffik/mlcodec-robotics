"""smolvla_base with the shapes of LIBERO: 8 state numbers, 7 actions, two cameras. Weights untouched: the model pads states and actions to 32 numbers itself."""

import json
import os
import shutil

from huggingface_hub import snapshot_download

s = snapshot_download("lerobot/smolvla_base")
shutil.rmtree("base", ignore_errors=True)
shutil.copytree(s, "base", symlinks=False)
p = "base/config.json"
c = json.load(open(p))
f = c["input_features"]
f["observation.state"]["shape"] = [8]
f.pop("observation.images.camera3")
c["output_features"]["action"]["shape"] = [7]
json.dump(c, open(p, "w"), indent=2)
print("base:", {k: v["shape"] for k, v in {**f, **c["output_features"]}.items()}, sorted(os.listdir("base")))
