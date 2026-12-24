"""The file is coded in the order that predicts best and read in the order it was given"""

import numpy as np
import pytest

from mlcodec_robotics import Reader, orders, write


def robot(n=9000, seed=0):
    """a state that follows the commands of a person through a controller, computed in float32"""
    r = np.random.default_rng(seed)
    goal = np.round(np.cumsum(r.normal(size=(n, 2)) * 3, 0)).astype(np.float32)
    s = np.zeros((n, 2), np.float32)
    for t in range(1, n):
        s[t] = s[t - 1] + np.float32(0.25) * (goal[t] - s[t - 1])
    return s, goal, np.repeat(np.arange(n // 100), 100)


def test_state_first_costs_nothing(tmp_path):
    s, a, ids = robot()
    t = (np.arange(len(ids)) % 100 / 10).astype(np.float32)
    write(tmp_path / "x", {"state": s, "t": t, "action": a, "n": np.arange(len(ids))}, ids)
    write(tmp_path / "y", {"action": a, "t": t, "state": s, "n": np.arange(len(ids))}, ids)
    x, y = ((tmp_path / k).stat().st_size for k in "xy")
    assert abs(x - y) < 0.03 * y and (tmp_path / "x").read_bytes()[:8] == b"MROBOT04"
    with Reader(tmp_path / "x") as r:
        assert r.columns == ["state", "t", "action", "n"] and r.verify()
        whole = r.load()
        assert (
            list(whole) == r.columns
            and whole["state"].tobytes() == s.tobytes()
            and whole["action"].tobytes() == a.tobytes()
        )
        for c, v in (("state", s), ("action", a), ("t", t)):
            assert r.load(columns=[c])[c].tobytes() == v.tobytes()
            assert r.window(5, 20, 30, [c])[c].tobytes() == v[520:550].tobytes()
        w = r.window(7, 0, 100)
        assert list(w) == r.columns and w["state"].tobytes() == s[700:800].tobytes()


def test_proposals():
    s, a, ids = robot()
    e = np.arange(0, len(ids) + 1, 100)
    c = lambda x: [x[:, 0].copy(), x[:, 1].copy()]
    assert orders.find([c(s), c(a)], e) == [1, 0] and orders.find([c(a), c(s)], e) is None
    assert orders.find([c(s)], e) is None and orders.find([c(s), c(a)], e[[0, -1]]) is None
    assert orders.find([[np.arange(9000)], c(s), [np.arange(9000) % 7], c(a)], e) == [0, 3, 2, 1]
    assert orders.find([[np.full(9000, np.nan)], [np.zeros(9000)], c(s)], e) is None


@pytest.mark.parametrize("bad", [[0, 0], [0, 2], [1], [True, False], "10", None])
def test_a_bad_order_is_refused(tmp_path, bad):
    import json
    import zlib

    from mlcodec_robotics.container import _FIXED

    s, a, ids = robot(2000)
    write(tmp_path / "x", {"state": s, "action": a}, ids)
    b = (tmp_path / "x").read_bytes()
    magic, nh, ni, _ = _FIXED.unpack(b[: _FIXED.size])
    h = json.loads(zlib.decompress(b[_FIXED.size : _FIXED.size + nh]))
    assert h["order"] == [1, 0]
    head = zlib.compress(json.dumps(h | {"order": bad}).encode())
    at = _FIXED.size + nh + h["model_len"] + h.get("repeats_len", 0)
    crc = zlib.crc32(b[at : at + ni], zlib.crc32(head))
    (tmp_path / "x").write_bytes(_FIXED.pack(magic, len(head), ni, crc) + head + b[_FIXED.size + nh :])
    with pytest.raises(ValueError):
        Reader(tmp_path / "x")
