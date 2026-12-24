import numpy as np
import pytest
from mlcodec_robotics.quality import Checker
from mlcodec_robotics.__main__ import main


def episodes(n=30, seed=0):
    r = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        T = int(r.integers(150, 250))
        t = np.arange(T)[:, None] / 30
        a = np.sin(t * r.uniform(0.5, 1.5, 4) + r.uniform(0, 6, 4)) * 40 + r.normal(0, 0.05, (T, 4))
        s = np.roll(a, 3, 0)
        s[:3] = a[0]
        out.append(np.round(np.c_[s + r.normal(0, 0.05, (T, 4)), a], 2).astype(np.float32))
    return out


names = [f"s{i}" for i in range(4)] + [f"a{i}" for i in range(4)]
groups = [0] * 4 + [1] * 4


def found(E):
    return {(f.episode, f.kind) for f in Checker(E, names, groups).findings(range(len(E)))}


def test_untouched():
    """a hard set: 30 short episodes whose speeds differ three times; a few may be named"""
    assert len({e for e, _ in found(episodes())} - {-1}) <= 2


@pytest.mark.parametrize("kind", ["idle", "surprise", "frozen", "cut", "jump", "delay"])
def test_damage(kind):
    E = episodes()
    e = E[7]
    r = np.random.default_rng(1)
    if kind == "idle":
        e[:] = e[0]
    if kind == "surprise":
        e[:, 1] += r.normal(0, 2, len(e)).astype(np.float32)
    if kind == "frozen":
        e[40:100, 2] = e[40, 2]
    if kind == "cut":
        e[:, 2] = np.minimum(e[:, 2], np.quantile(e[:, 2], 0.8))
    if kind == "jump":
        E[7] = np.delete(e, np.s_[60:85], 0)
    if kind == "delay":
        e[9:, 4:] = e[:-9, 4:].copy()
    assert (7, kind) in found(E)


def test_turn():
    E = episodes()
    for e in E:
        e[:, 0] = np.linspace(-1, 1, len(e))
    assert not [f for f in Checker(E, names, groups).findings(range(30)) if f.kind == "turn"]
    for i in (3, 9):
        E[i][:, 0] = (np.linspace(2.5, 4, len(E[i])) + np.pi) % (2 * np.pi) - np.pi
    (f,) = [f for f in Checker(E, names, groups).findings(range(30)) if f.kind == "turn"]
    assert f.column == "s0" and "2 of 30 episodes, 2 times, first in episode 3" in f.text


def test_folder(tmp_path, capsys):
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq

    E = episodes()
    E[7][:] = E[7][0]
    X = np.concatenate(E)
    d = tmp_path / "set"
    (d / "data/chunk-000").mkdir(parents=True)
    (d / "meta").mkdir()
    ty = pa.list_(pa.float32(), 4)
    f = np.concatenate([np.arange(len(e)) for e in E])
    pq.write_table(
        pa.table(
            {
                "observation.state": pa.array(list(X[:, :4]), ty),
                "action": pa.array(list(X[:, 4:]), ty),
                "episode_index": np.repeat(np.arange(len(E)), [len(e) for e in E]),
                "frame_index": f,
                "timestamp": (f / 30).astype(np.float32),
                "index": np.arange(len(X)),
                "task_index": np.zeros(len(X), np.int64),
            }
        ),
        d / "data/chunk-000/file-000.parquet",
    )
    json.dump({"codebase_version": "v3.0", "fps": 30, "features": {}}, open(d / "meta/info.json", "w"))
    assert main(["check", str(d), "--json", str(tmp_path / "f.json")]) == 0
    assert "episode 7: idle" in capsys.readouterr().out
    assert 7 in json.load(open(tmp_path / "f.json"))["episodes"]
