import pickle

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mlcodec_robotics.container import write
from mlcodec_robotics.torch_data import EpisodeWindows

LENGTHS = [20, 1, 37]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    r = np.random.default_rng(0)
    T = sum(LENGTHS)
    cols = {
        "state": r.normal(size=(T, 3)).astype(np.float32),
        "row": np.arange(T),
        "flag": r.integers(0, 2, T).astype(bool),
        "count": r.integers(0, 9, T).astype(np.uint16),
    }
    path = tmp_path_factory.mktemp("torch") / "a.mrob"
    write(path, cols, np.repeat([0, 1, 2], LENGTHS), max_block_rows=16)
    return path, cols


def check(item, cols, i, window):
    end = next(e for e in np.cumsum(LENGTHS) if e > i)
    rows = np.minimum(np.arange(i, i + window), end - 1)
    assert item["is_pad"].tolist() == [bool(j >= end) for j in range(i, i + window)]
    for k in cols:
        assert item[k].numpy().dtype == cols[k].dtype
        assert item[k].numpy().tobytes() == cols[k][rows].tobytes(), (k, i)


@pytest.mark.parametrize("cache,preload", [(0, False), (2, False), (0, True)])
def test_items(data, cache, preload):
    path, cols = data
    ds = EpisodeWindows(path, 8, cache_episodes=cache, preload=preload)
    assert len(ds) == sum(LENGTHS)
    for i in range(len(ds)):
        check(ds[i], cols, i, 8)
    ds[0]["state"].zero_()
    check(ds[0], cols, 0, 8)
    check(pickle.loads(pickle.dumps(ds))[25], cols, 25, 8)
    with pytest.raises(IndexError):
        ds[len(ds)]
    assert list(EpisodeWindows(path, 4, columns=["row"])[19]) == ["row", "is_pad"]


@pytest.mark.parametrize("workers", [0, 2])
def test_loader(data, workers):
    path, cols = data
    ds = EpisodeWindows(path, 5, cache_episodes=2)
    ds[0]
    seen = 0
    for batch in torch.utils.data.DataLoader(ds, batch_size=13, num_workers=workers):
        for j in range(len(batch["is_pad"])):
            check({k: v[j] for k, v in batch.items()}, cols, seen, 5)
            seen += 1
    assert seen == len(ds)


@pytest.mark.parametrize("cache,preload", [(0, False), (2, False), (0, True)])
def test_batches_equal_single_items(data, cache, preload):
    path, cols = data
    ds = EpisodeWindows(path, 6, cache_episodes=cache, preload=preload)
    order = np.random.default_rng(1).permutation(len(ds)).tolist() + [3, 3, -1]
    b = ds[order]
    assert list(b) == [*cols, "is_pad"]
    for j, i in enumerate(order):
        check({k: v[j] for k, v in b.items()}, cols, i % len(ds), 6)
    b["state"].zero_()
    check(ds[3], cols, 3, 6)
    for bad in ([], [len(ds)], [-len(ds) - 1]):
        with pytest.raises(IndexError):
            ds[bad]


@pytest.mark.parametrize("preload,workers", [(True, 0), (True, 2), (False, 2)])
def test_batch_loader(data, preload, workers):
    path, cols = data
    ds = EpisodeWindows(path, 5, preload=preload, cache_episodes=2)
    seen = []
    for b in ds.loader(9, shuffle=True, generator=torch.Generator().manual_seed(4), num_workers=workers):
        for j in range(len(b["is_pad"])):
            i = int(b["row"][j, 0])
            seen.append(i)
            check({k: v[j] for k, v in b.items()}, cols, i, 5)
    assert sorted(seen) == list(range(len(ds)))
