import json
import shutil

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq

from mlcodec_robotics import lerobot
from mlcodec_robotics.__main__ import main
from mlcodec_robotics.container import Reader

LENGTHS = [40, 1, 75, 33]


def table(ep, n, start, extra=False):
    r = np.random.default_rng(ep)
    state = np.cumsum(r.normal(size=(n, 4)), 0).astype(np.float32)
    state[0, 0] = np.nan
    state[-1, 1] = -0.0
    flat = pa.array(state.ravel(), pa.float32())
    cols = {
        "observation.state": pa.FixedSizeListArray.from_arrays(flat, 4),
        "action": pa.ListArray.from_arrays(
            pa.array(np.arange(n + 1) * 2, pa.int32()), pa.array(r.normal(size=2 * n), pa.float64())
        ),
        "timestamp": pa.array((np.arange(n) / 30).astype(np.float32)),
        "frame_index": pa.array(np.arange(n), pa.int64()),
        "episode_index": pa.array(np.full(n, ep), pa.int64()),
        "index": pa.array(start + np.arange(n), pa.int64()),
        "done": pa.array(np.arange(n) == n - 1),
        "small": pa.array(r.integers(0, 200, n).astype(np.uint8)),
    }
    if extra:
        cols["task"] = pa.array(["pick"] * n)
        cols["ragged"] = pa.array([[1] * (i % 3) for i in range(n)], pa.list_(pa.int64()))
    t = pa.table(cols)
    features = {name: {} for name in cols}
    return t.replace_schema_metadata({"huggingface": json.dumps({"info": {"features": features}})})


def dataset(root, layout, extra=False):
    tables, start = [], 0
    for ep, n in enumerate(LENGTHS):
        tables.append(table(ep, n, start, extra))
        start += n
    d = root / "data" / "chunk-000"
    d.mkdir(parents=True)
    if layout == "v2":
        for ep, t in enumerate(tables):
            pq.write_table(t, d / f"episode_{ep:06d}.parquet")
    else:
        pq.write_table(pa.concat_tables(tables[:2]), d / "file-000.parquet")
        pq.write_table(pa.concat_tables(tables[2:]), d / "file-001.parquet")
    (root / "meta").mkdir()
    (root / "meta" / "info.json").write_text("{}")
    return root


def files(root):
    return sorted(p.relative_to(root).as_posix() for p in (root / "data").rglob("*.parquet"))


def bits(column):
    a = column.combine_chunks()
    if hasattr(a, "flatten") and not pa.types.is_struct(a.type) and "list" in str(a.type):
        a = a.flatten()
    return a.to_numpy(zero_copy_only=False).tobytes()


@pytest.mark.parametrize("layout", ["v2", "v3"])
def test_round_trip(tmp_path, layout):
    src = dataset(tmp_path / "src", layout)
    out = tmp_path / "out"
    f = tmp_path / "d.mrob"
    lerobot.compress(src, f)
    assert lerobot.verify(src, f)["rows"] == sum(LENGTHS)
    lerobot.restore(f, out)
    assert files(out) == files(src) and not (out / "meta").exists()
    for rel in files(src):
        a, b = pq.ParquetFile(src / rel).read(), pq.ParquetFile(out / rel).read()
        assert a.schema.equals(b.schema, check_metadata=True)
        for name in a.column_names:
            assert bits(a[name]) == bits(b[name]), name
    assert lerobot.verify(out, f)
    with pytest.raises(FileExistsError):
        lerobot.restore(f, out)
    with Reader(f) as r:
        assert r.episodes == [0, 1, 2, 3] and r.episode(1)["observation.state"].shape == (1, 4)


def test_other_columns(tmp_path):
    src = dataset(tmp_path / "src", "v3", extra=True)
    f = tmp_path / "d.mrob"
    with pytest.raises(ValueError, match="task, ragged"):
        lerobot.compress(src, f)
    with pytest.warns(UserWarning, match="task, ragged"):
        lerobot.compress(src, f, skip_other=True)
    with Reader(f) as r:
        assert r.meta["skipped_columns"] == ["task", "ragged"] and "task" not in r.columns
    assert lerobot.verify(src, f)["skipped_columns"] == ["task", "ragged"]
    with pytest.warns(UserWarning):
        lerobot.restore(f, tmp_path / "out")
    t = pq.ParquetFile(tmp_path / "out" / files(src)[0]).read()
    assert "task" not in t.column_names and b"task" not in t.schema.metadata[b"huggingface"]


def test_nulls_and_missing_index(tmp_path):
    d = tmp_path / "a" / "data" / "chunk-000"
    d.mkdir(parents=True)
    pq.write_table(pa.table({"episode_index": [0, 0], "x": pa.array([1.0, None])}), d / "file-000.parquet")
    with pytest.raises(ValueError, match="'x' has nulls"):
        lerobot.compress(tmp_path / "a", tmp_path / "d.mrob")
    pq.write_table(pa.table({"x": [1.0, 2.0]}), d / "file-000.parquet")
    with pytest.raises(ValueError, match="episode_index"):
        lerobot.compress(tmp_path / "a", tmp_path / "d.mrob")


def test_verify_sees_a_change_and_cli(tmp_path, capsys):
    src = dataset(tmp_path / "src", "v2")
    f = str(tmp_path / "d.mrob")
    assert main(["compress", str(src), f]) == 0 and main(["verify", str(src), f]) == 0
    assert main(["info", f]) == 0 and main(["restore", f, str(tmp_path / "out")]) == 0
    assert "observation.state  float32 x 4" in capsys.readouterr().out
    other = tmp_path / "other"
    shutil.copytree(src, other)
    p = other / files(src)[2]
    t = pq.ParquetFile(p).read()
    i = t.column_names.index("frame_index")
    pq.write_table(t.set_column(i, t.schema.field(i), pa.array(np.arange(t.num_rows) + 1)), p)
    assert main(["verify", str(other), f]) == 1
    assert "frame_index" in capsys.readouterr().err
