"""Training on stored, rounded keys and values of the frozen language model: close to the exact pass, refused where they do not belong"""

import json
import pickle
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lerobot.policies.smolvla.modeling_smolvla")
pytest.importorskip("transformers")
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from mlcodec_robotics import frozen, storage  # noqa: F401
from mlcodec_robotics.dataset import pack, unpack
from mlcodec_robotics.keys import Keys, write_keys
from test_frozen import make, run

CAMS = ["observation.images.a", "observation.images.b"]
TASKS = ["do", "put the red cube into the box on the left"]


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("k")
    r = np.random.default_rng(0)
    S = lambda n: {"dtype": "float32", "shape": (n,), "names": None}
    pic = {"dtype": "image", "shape": (60, 80, 3), "names": ["height", "width", "channels"]}
    d = LeRobotDataset.create(
        "a/b",
        fps=10,
        root=tmp / "d",
        use_videos=False,
        features={"observation.state": S(6), "action": S(6), **{k: pic for k in CAMS}},
    )
    scene = {k: r.integers(0, 256, (60, 80, 3)) for k in CAMS}
    for e in range(4):
        for t in range(6):
            shot = {k: v.copy() for k, v in scene.items()}
            for k in CAMS:
                shot[k][10 + 5 * t : 20 + 5 * t, 8 * e : 8 * e + 12] = 40 * e
            row = {k: r.normal(size=6).astype(np.float32) for k in ("observation.state", "action")}
            d.add_frame({**row, "task": TASKS[e % 2], **{k: v.astype(np.uint8) for k, v in shot.items()}})
        d.save_episode()
    d.finalize()
    pack(tmp / "d", tmp / "p")
    return tmp


def policy(**kw):
    p = make(torch.bfloat16, **kw)
    w = p.model.vlm_with_expert
    for m in (
        p.model.state_proj,
        p.model.action_in_proj,
        p.model.action_out_proj,
        p.model.action_time_mlp_in,
        p.model.action_time_mlp_out,
        w.lm_expert,
    ):
        m.float()
    return p


def batch(root, p, rows, on):
    frozen.served.clear()
    frozen.wanted = on
    x = LeRobotDataset(
        "a/b", root=root, delta_timestamps={"action": [i / 10 for i in range(8)], **{k: [0] for k in CAMS}}
    )
    pre, _ = make_pre_post_processors(p.config, dataset_stats=x.meta.stats)
    return pre(next(iter(torch.utils.data.DataLoader(torch.utils.data.Subset(x, rows), len(rows)))))


@pytest.fixture(autouse=True)
def clean():
    yield
    frozen.wanted = False
    frozen.served.clear()


def off(g, h):
    return (
        (sum((g[n] - h[n]).float().square().sum() for n in g) / sum(g[n].float().square().sum() for n in g))
        .sqrt()
        .item()
    )


@pytest.mark.parametrize(
    "bits,kw", [(4, {}), (1, {}), (4, {"add_image_special_tokens": True, "self_attn_every_n_layers": 3})]
)
def test_close_to_the_exact_pass(packed, bits, kw):
    p = policy(**kw)
    root = packed / "p"
    info = write_keys(root, p, bits, batch_size=5, device="cpu", num_workers=0, overwrite=True)
    k = Keys(root)
    assert (
        info["rows"] == 24
        and 0 < info["error"] < {4: 0.05, 1: 0.5}[bits]
        and k.verify()
        and pickle.loads(pickle.dumps(k)).shape == k.shape
    )
    assert not frozen.wanted and frozen.kinds == ("keys", "features") and not (root / "mrob/keys.tmp").exists()
    for rows in ([1, 8, 15, 20], [0, 2, 13]):  # both texts, then one text alone, whose empty places are left out
        frozen.speed_up(p)
        l, g = run(p, batch(root, p, rows, False))
        b = batch(root, p, rows, True)
        assert b[CAMS[0]].dtype == torch.int16 and b[CAMS[1]].shape[-1] == 1
        q = frozen.speed_up(p)
        l1, g1 = run(q, b)
        most = {4: 0.05, 1: 0.3}[bits]
        assert g.keys() == g1.keys() and abs(l1 - l) < most * abs(l) and 0 < off(g, g1) < most, (l, l1, off(g, g1))
    assert (root / "mrob/keys/keys.bin").stat().st_size == 24 * info["bytes"]


def test_refusals(packed):
    p = policy()
    root = packed / "p"
    write_keys(root, p, 2, batch_size=8, device="cpu", num_workers=0, overwrite=True)
    with pytest.raises(FileExistsError):
        write_keys(root, p, 2, device="cpu")
    with pytest.raises(ValueError, match="6 bits"):
        write_keys(root, p, 8, device="cpu", overwrite=True)
    b = batch(root, p, [1, 2], True)
    frozen.speed_up(p)
    run(p, b)
    with pytest.raises(ValueError, match="another text"):
        run(p, {**b, "observation.language.tokens": b["observation.language.tokens"].roll(1, 1)})
    with pytest.raises(ValueError, match="another order"):
        run(p, {**b, CAMS[0]: b[CAMS[1]], CAMS[1]: b[CAMS[0]]})
    with pytest.raises(ValueError, match="another order"):
        run(p, {k: v for k, v in b.items() if k != CAMS[1]})
    q = policy()
    next(q.model.vlm_with_expert.get_vlm_model().text_model.parameters()).data[0, 0] += 1
    with pytest.raises(ValueError, match="another vision model"):
        frozen.speed_up(q)
    next(p.model.vlm_with_expert.get_vlm_model().text_model.parameters()).requires_grad = True
    with pytest.raises(ValueError, match="being trained"):
        run(p, b)
    bad = packed / "bad"  # a copy: Windows does not let a file change that `p` still reads
    shutil.copytree(root / "mrob/keys", bad / "mrob/keys")
    f = bad / "mrob/keys/keys.bin"
    raw = bytearray(f.read_bytes())
    raw[100] ^= 1
    f.write_bytes(raw)
    with pytest.raises(ValueError, match="damaged"):
        Keys(bad).verify()
    f.write_bytes(raw[:-2])
    with pytest.raises(ValueError, match="wrong size"):
        Keys(bad)
    with pytest.raises(ValueError, match="rename_map"):
        write_keys(root, policy(), 2, {k: k + "x" for k in CAMS}, device="cpu", overwrite=True)
    j = bad / "mrob/keys/keys.json"
    j.write_text(json.dumps({**json.loads(j.read_text()), "format": 1}))
    with pytest.raises(ValueError, match="another version"):
        Keys(bad)
    unpack(root, packed / "u")
    assert not (packed / "u/mrob").exists()
