import json

import numpy as np
import pytest

pytest.importorskip("lerobot.datasets.storage")
torch = pytest.importorskip("torch")
from lerobot.datasets.lerobot_dataset import LeRobotDataset

import mlcodec_robotics.storage  # noqa: F401  registers the format with LeRobot
from mlcodec_robotics.dataset import pack


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    w = tmp_path_factory.mktemp("w")
    r = np.random.default_rng(0)
    d = LeRobotDataset.create(
        "a/b",
        10,
        {
            "observation.state": {"dtype": "float32", "shape": (3,), "names": None},
            "action": {"dtype": "float32", "shape": (3,), "names": None},
            "observation.image": {"dtype": "image", "shape": (32, 48, 3), "names": ["height", "width", "channels"]},
        },
        root=w / "src",
        use_videos=False,
    )
    for e in range(3):
        for t in range(12 + e):
            y = np.linspace(0, 200, 48, dtype=np.uint8)[None, :, None] + np.uint8(t)
            d.add_frame(
                {
                    "observation.state": r.normal(size=3).astype(np.float32),
                    "action": r.normal(size=3).astype(np.float32),
                    "observation.image": np.broadcast_to(y, (32, 48, 3)).copy(),
                    "task": f"task {e % 2}",
                }
            )
        d.save_episode()
    d.finalize()
    pack(w / "src", w / "packed")
    return w


@pytest.mark.parametrize("episodes", [None, [2, 0]])
@pytest.mark.parametrize("delta", [None, {"action": [0, 0.1, 0.2, 5.0], "observation.image": [-0.1, 0]}])
def test_same_samples(folders, episodes, delta):
    a, b = (
        LeRobotDataset("a/b", root=folders / k, episodes=episodes, delta_timestamps=delta) for k in ("src", "packed")
    )
    assert len(a) == len(b) > 0
    for i in (*range(len(a)), -1):
        x, y = a[i], b[i]
        assert x.keys() == y.keys()
        for k in x:
            assert (
                (x[k].dtype, x[k].shape) == (y[k].dtype, y[k].shape) and torch.equal(x[k], y[k])
                if isinstance(x[k], torch.Tensor)
                else x[k] == y[k]
            ), k


@pytest.mark.parametrize("start", ["fork", "spawn"])
def test_workers(folders, start):
    if start not in torch.multiprocessing.get_all_start_methods():
        pytest.skip(f"this system has no {start}")
    d = LeRobotDataset("a/b", root=folders / "packed")
    one = [b["action"] for b in torch.utils.data.DataLoader(d, batch_size=5)]
    two = [
        b["action"] for b in torch.utils.data.DataLoader(d, batch_size=5, num_workers=2, multiprocessing_context=start)
    ]
    assert len(one) == len(two) and all(map(torch.equal, one, two))


def test_quantiles(folders):
    s = json.load(open(folders / "packed/meta/stats.json"))["action"]
    d = LeRobotDataset("a/b", root=folders / "src")
    x = np.stack([np.asarray(d[i]["action"]) for i in range(len(d))])
    assert {"q01", "q99"} <= s.keys()
    assert np.all(np.asarray(s["q01"]) <= np.asarray(s["q99"]))
    print(s["q01"], np.quantile(x, 0.01, 0))
