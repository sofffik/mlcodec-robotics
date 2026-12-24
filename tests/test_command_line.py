"""The commands as a user types them, in a process of their own: this also proves that every module parses on this Python."""

import json
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import mlcodec_robotics


def run(*args, ok=True):
    r = subprocess.run([sys.executable, "-m", "mlcodec_robotics", *map(str, args)], capture_output=True, text=True)
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    return r.stdout + r.stderr


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "set"
    (root / "data").mkdir(parents=True)
    (root / "meta").mkdir()
    (root / "meta/info.json").write_text(json.dumps({"codebase_version": "v3.0", "fps": 30}))
    n = 400
    state = np.round(np.cumsum(np.random.default_rng(0).normal(size=(n, 4)), 0), 2).astype("f4")
    table = pa.table(
        {"observation.state": pa.FixedSizeListArray.from_arrays(state.ravel(), 4), "episode_index": np.arange(n) // 40}
    )
    pq.write_table(table, root / "data/file-000.parquet")
    return root


def test_whole_round(folder, tmp_path):
    assert "read back and compared" in run("pack", folder, tmp_path / "packed")
    assert "unpacked" in run("unpack", tmp_path / "packed", tmp_path / "again")
    a, b = (pq.read_table(p / "data/file-000.parquet") for p in (folder, tmp_path / "again"))
    assert a.equals(b)
    assert (tmp_path / "again/meta/info.json").read_bytes() == (folder / "meta/info.json").read_bytes()


def test_numbers_only(folder, tmp_path):
    run("compress", folder, tmp_path / "x.mrob")
    assert "observation.state" in run("info", tmp_path / "x.mrob")
    assert "identical: 400 rows" in run("verify", folder, tmp_path / "x.mrob")
    run("restore", tmp_path / "x.mrob", tmp_path / "back")
    assert "episodes to look at" in run("check", folder)


def test_errors_are_one_line(tmp_path):
    assert run("info", tmp_path / "missing.mrob", ok=False).startswith("error: ")
    (tmp_path / "bad.mrob").write_bytes(b"not a file of this package" * 9)
    assert run("info", tmp_path / "bad.mrob", ok=False).startswith("error: ")
    assert mlcodec_robotics.__version__ in run("--version")
