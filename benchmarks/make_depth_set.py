"""A small dataset with a depth camera, written by LeRobot itself with its default depth video.    python make_depth_set.py FOLDER"""

import sys
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

h, w = 240, 320
f = {
    "observation.state": dict(dtype="float32", shape=(3,), names=None),
    "action": dict(dtype="float32", shape=(3,), names=None),
    "observation.images.depth": dict(
        dtype="video", shape=(h, w, 1), names=["height", "width", "channels"], info={"is_depth_map": True}
    ),
    "observation.images.top": dict(dtype="video", shape=(h, w, 3), names=["height", "width", "channels"]),
}
d = LeRobotDataset.create("made/depth", fps=30, features=f, root=sys.argv[1])
y, x = np.mgrid[:h, :w]
r = np.random.default_rng(0)
for e in range(4):
    for t in range(40 + 5 * e):
        z = 700 + 1.5 * x + y + 4 * t + 9 * np.sin(x / 9 + e) + r.normal(0, 1.5, x.shape)
        z[60:90, 100 + t : 140 + t] = 0
        d.add_frame(
            {
                "observation.state": r.normal(size=3).astype("f4"),
                "action": r.normal(size=3).astype("f4"),
                "observation.images.depth": z.astype(np.uint16)[..., None],
                "observation.images.top": np.stack([x + t, y, x + y], -1).astype(np.uint8),
                "task": "look",
            }
        )
    d.save_episode()
d.finalize()
print({k: v for k, v in d.meta.features["observation.images.depth"].items()})
