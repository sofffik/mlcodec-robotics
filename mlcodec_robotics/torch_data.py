"""A torch Dataset of fixed-length windows read straight from a `.mrob` file. Copyright (c) 2026 Sofia Budman."""

import os
import shutil
import threading
from collections import OrderedDict

import numpy as np
import torch

from .container import Reader


_SIGNED = {torch.uint16: torch.int16, torch.uint32: torch.int32, torch.uint64: torch.int64}


def _shared_memory():
    """free bytes for memory shared between processes; writing past it on Linux kills the process without an exception"""
    try:
        return shutil.disk_usage("/dev/shm").free if os.path.isdir("/dev/shm") else 1 << 62
    except OSError:
        return 0


class EpisodeWindows(torch.utils.data.Dataset):
    """Item i: the `window` rows that start at row i of the whole file, as a dict of tensors plus `is_pad`.

    A window never crosses into the next episode: past the end the last row repeats and `is_pad` is True there.
    A list of indices gives a whole batch at once; `loader` uses that and is much faster than batching single items.

    `preload=True` decodes the file once, on opening, into memory that all workers share. "auto" does so when the decoded
    columns take at most `preload_limit` bytes and at most half of the free shared memory (Docker gives 64 MB unless told
    otherwise). Otherwise blocks are decoded when asked for, and `cache_episodes` > 0 keeps
    that many decoded episodes (least recently used goes first) in each worker; with a preloaded file it has no effect.

    `frames`: a file made by `compress_frames`. Item i then also holds the picture of row i + k for every k in `frame_offsets`
    (rows outside the episode repeat its first or last one) and every camera: uint8, offsets x height x width x 3.

    With `columns` that leave out the last stored column the file's checksums are not verified (see docs/reference.md, Reader).
    """

    def __init__(
        self,
        path,
        window,
        columns=None,
        cache_episodes=0,
        preload="auto",
        preload_limit=1 << 30,
        frames=None,
        cameras=None,
        frame_offsets=(0,),
    ):
        if window < 1:
            raise ValueError("window must be at least 1")
        self.reader = Reader(path)
        self.window = int(window)
        self.columns = self.reader.columns if columns is None else list(columns)
        unknown = [c for c in self.columns if c not in self.reader.columns]
        if unknown:
            raise KeyError(f"no such columns: {unknown}")
        if "is_pad" in self.columns:
            raise ValueError("a column named 'is_pad' would be overwritten; leave it out of columns")
        self.cache_episodes = int(cache_episodes)
        self.pictures = None
        if frames is not None:
            from .frames import FrameReader

            self.pictures = FrameReader(frames)
            self.cameras = self.pictures.columns if cameras is None else list(cameras)
            self.frame_offsets = [int(k) for k in frame_offsets]
            if not self.frame_offsets or [c for c in self.cameras if c not in self.pictures.columns]:
                raise ValueError("no such cameras, or no frame offsets")
            for c in self.cameras:
                if [self.pictures.length(c, e) for e in self.pictures.episodes(c)] != [
                    self.reader.length(e) for e in self.reader.episodes
                ] or self.pictures.episodes(c) != list(self.reader.episodes):
                    raise ValueError("the two files hold different episodes")
        self._ends = np.cumsum([self.reader.length(e) for e in self.reader.episodes], dtype=np.int64)
        self._reset()
        self._types = {c: torch.from_numpy(np.empty(0, self.reader.schema[c][0])).dtype for c in self.columns}
        size = (
            sum(self.reader.schema[c][0].itemsize * self.reader.schema[c][1] for c in self.columns) * self.reader.rows
        )
        self._data = (
            self._load()
            if preload is True or (preload == "auto" and size <= min(preload_limit, _shared_memory() // 2))
            else None
        )

    def _load(self):
        r = self.reader
        whole = {}
        for c in self.columns:
            _, width, ndim = r.schema[c]
            whole[c] = torch.empty((r.rows, width) if ndim == 2 else (r.rows,), dtype=self._types[c]).share_memory_()
        views = {c: t.numpy() for c, t in whole.items()}

        r.load(self.columns, out=views)
        # pickle cannot carry torch.uint16/32/64, so those columns are kept as signed numbers with the same bits
        whole = {c: t.view(_SIGNED.get(t.dtype, t.dtype)) for c, t in whole.items()}
        return whole

    def loader(
        self,
        batch_size: int,
        shuffle: bool = False,
        drop_last: bool = False,
        generator: torch.Generator | None = None,
        **options,
    ) -> torch.utils.data.DataLoader:
        """a DataLoader whose workers build whole batches; other arguments go to torch.utils.data.DataLoader"""
        from torch.utils.data import BatchSampler, DataLoader, RandomSampler, SequentialSampler

        order = RandomSampler(self, generator=generator) if shuffle else SequentialSampler(self)
        return DataLoader(self, sampler=BatchSampler(order, batch_size, drop_last), batch_size=None, **options)

    def _pictures(self, i):
        k = int(np.searchsorted(self._ends, i, side="right"))
        ep = self.reader.episodes[k]
        n = self.reader.length(ep)
        rows = np.clip(i - (int(self._ends[k]) - n) + np.array(self.frame_offsets), 0, n - 1)
        out = {}
        for c in self.cameras:
            if np.ptp(rows) <= 2 * self.pictures.gop:
                a = int(rows.min())
                x = self.pictures.frames(c, ep, a, int(rows.max()) - a + 1)[rows - a]
            else:
                x = np.concatenate([self.pictures.frames(c, ep, int(q), 1) for q in rows])
            out[c] = torch.from_numpy(
                x.astype(np.int32) if x.dtype == np.uint16 else x
            )  # PyTorch has few operations for uint16
        return out

    def batch(self, indices) -> dict[str, torch.Tensor]:
        """the items `indices`, stacked"""
        i = np.asarray(indices, dtype=np.int64)
        if i.ndim != 1 or not i.size:
            raise IndexError("a batch needs a non-empty list of indices")
        i = np.where(i < 0, i + len(self), i)
        if i.min() < 0 or i.max() >= len(self):
            raise IndexError("index outside the dataset")
        k = np.searchsorted(self._ends, i, side="right")
        want = i[:, None] + np.arange(self.window)
        rows = np.minimum(want, self._ends[k, None] - 1)
        out = {}
        if self._data is not None:
            flat = torch.from_numpy(rows.ravel())
            for c, t in self._data.items():
                out[c] = t.index_select(0, flat).reshape(rows.shape + t.shape[1:]).view(self._types[c])
        else:
            new = {}
            for e in np.unique(k):
                at = np.flatnonzero(k == e)
                n = self.reader.length(self.reader.episodes[e])
                local = rows[at] - (int(self._ends[e]) - n)
                if self.cache_episodes > 0:
                    a, b = 0, n
                    data = self._episode(self.reader.episodes[e])
                else:
                    a, b = int(local.min()), int(local.max()) + 1
                    data = self.reader.window(self.reader.episodes[e], a, b - a, self.columns)
                for c, x in data.items():
                    if c not in new:
                        new[c] = np.empty(rows.shape + x.shape[1:], x.dtype)
                    new[c][at] = x[local - a]
            out = {c: torch.from_numpy(new[c]) for c in self.columns}
        out["is_pad"] = torch.from_numpy(want != rows)
        if self.pictures is not None:
            shots = [self._pictures(int(j)) for j in i]
            out.update({c: torch.stack([s[c] for s in shots]) for c in self.cameras})
        return out

    def _reset(self):
        self._cache = OrderedDict()
        self._lock = threading.Lock()

    def __getstate__(self):
        state = dict(self.__dict__)
        del state["_cache"], state["_lock"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._reset()

    def __len__(self):
        return self.reader.rows

    def _episode(self, ep):
        with self._lock:
            data = self._cache.get(ep)
            if data is not None:
                self._cache.move_to_end(ep)
                return data
        data = self.reader.episode(ep, self.columns)
        with self._lock:
            self._cache[ep] = data
            while len(self._cache) > self.cache_episodes:
                self._cache.popitem(last=False)
        return data

    def __getitem__(self, i):
        if isinstance(i, (list, tuple, np.ndarray)):
            return self.batch(i)
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        k = int(np.searchsorted(self._ends, i, side="right"))
        ep = self.reader.episodes[k]
        n = self.reader.length(ep)
        start = i - (int(self._ends[k]) - n)
        have = min(self.window, n - start)
        if self._data is not None:
            data = {c: t[i : i + have].view(self._types[c]).numpy() for c, t in self._data.items()}
        elif self.cache_episodes > 0:
            data = {c: a[start : start + have] for c, a in self._episode(ep).items()}
        else:
            data = self.reader.window(ep, start, have, self.columns)
        # indexing with an array copies, so a caller cannot write into the cache
        rows = np.minimum(np.arange(self.window), have - 1)
        item = {c: torch.from_numpy(np.asarray(a[rows])) for c, a in data.items()}
        item["is_pad"] = torch.arange(self.window) >= have
        if self.pictures is not None:
            item.update(self._pictures(i))
        return item
