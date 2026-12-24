"""A packed folder as a LeRobot dataset: the same samples, so every LeRobot policy trains on it unchanged.
Copyright (c) 2026 Sofia Budman.

    import mlcodec_robotics.storage                                    # tells LeRobot (0.7 or later) about the format
    LeRobotDataset("me/my_dataset", root="packed", delta_timestamps={"action": [0, .02, .04]})

or, for a whole training run, `python -m mlcodec_robotics train --dataset.root=packed --policy.type=act ...`: LeRobot's own script.

This reader takes LeRobot's own `DatasetReader` and replaces only where rows and frames come from. Numbers are decoded once, on opening,
into memory that all workers share. mp4 files are read by LeRobot's own decoder.
"""

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets.dataset_reader import DatasetReader
from lerobot.datasets.io_utils import pil_to_chw_tensor
from lerobot.datasets.storage import register_dataset_reader
from lerobot.datasets.utils import delta_window, task_name
from lerobot.datasets.video_utils import (
    FrameTimestampError,
    apply_rgb_transforms,
    convert_image_depth_units,
    dequantize_depth_frames,
    normalize_rgb_frames,
)

from .dataset import FOLDER, FORMAT, intact, manifest
from . import frozen
from .torch_data import EpisodeWindows
from .video import VideoReader, frame_of


def localize_root(repo_id, root, revision=None, token=None, force_cache_sync=False, **_):
    raise ValueError("packed folders are read from a local disk; download the folder first")


def _split(x, n):
    return [x[i : i + n] for i in range(0, len(x), n)]


class PackedReader(DatasetReader):
    def __init__(
        self,
        meta,
        root,
        episodes=None,
        delta_timestamps=None,
        image_transforms=None,
        tolerance_s=1e-4,
        return_uint8=False,
        depth_output_unit="mm",
        revision=None,
        token=None,
        video_decoder_cache_size=None,
        preload="auto",
    ):
        super().__init__(
            meta=meta,
            root=Path(meta.root),
            episodes=episodes,
            tolerance_s=tolerance_s,
            video_backend=None,
            delta_timestamps=delta_timestamps,
            image_transforms=image_transforms,
            return_uint8=return_uint8,
            depth_output_unit=depth_output_unit,
        )
        own = self.root / FOLDER
        m = manifest(self.root)
        t = m["tables"] or {}
        if "numbers" not in t:
            raise ValueError("this packed folder kept its parquet files; unpack it to read it")
        self._numbers = EpisodeWindows(own / t["numbers"], 1, preload=preload, cache_episodes=4)
        self._pictures = None
        self._other = None
        if "pictures" in t:
            from .frames import FrameReader

            self._pictures = FrameReader(own / t["pictures"])
        if "other" in t:
            import pyarrow.parquet as pq

            intact(self.root, m, t["other"])
            self._other = pq.read_table(own / t["other"])
        self._coded = {d["path"]: d["stored"] for d in m["files"] if d["how"] == "video"}
        self._videos = OrderedDict()
        r = self._numbers.reader
        self._ends = self._numbers._ends
        self._starts = np.r_[0, self._ends[:-1]]
        ids = np.asarray(r.episodes)
        if not np.array_equal(ids, np.arange(len(ids))):
            raise ValueError("episodes are not numbered 0, 1, 2, ...")
        self._rows = (
            np.arange(r.rows)
            if self.episodes is None
            else np.concatenate(
                [np.arange(self._starts[e], self._ends[e]) for e in sorted(self.episodes)] or [np.zeros(0, np.int64)]
            )
        )
        have = set(meta.features) | set(getattr(self._other, "column_names", []))
        self._plain = [c for c in self._numbers.columns if c in have]
        self._words = [c for c in getattr(self._other, "column_names", [])]
        self._shots = list(self._pictures.columns) if self._pictures else []
        self.features = frozen.serve(self, image_transforms)
        self._ready = [c for c in meta.camera_keys if self.features and c in self.features.info["cameras"]]

    def pictures_again(self):
        self.features, self._ready = None, []

    # the parent's Arrow table is not used
    def try_load(self):
        return True

    def load_and_activate(self):
        return None

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_videos"] = OrderedDict()
        return d

    @property
    def num_frames(self):
        return len(self._rows)

    @property
    def absolute_to_relative_idx(self):
        return None if self.episodes is None else dict(zip(self._rows.tolist(), range(len(self._rows))))

    def _numeric(self, column, rows):
        """the rows of a numeric column as LeRobot gives them: float32, int64 or bool"""
        w = self._numbers
        if w._data is not None:
            t = w._data[column].index_select(0, torch.from_numpy(rows)).view(w._types[column])
        else:
            k = np.searchsorted(self._ends, rows, side="right")
            a = None
            for e in np.unique(k):
                x = w._episode(int(e))[column]
                at = np.flatnonzero(k == e)
                if a is None:
                    a = np.empty((len(rows), *x.shape[1:]), x.dtype)
                a[at] = x[rows[at] - self._starts[e]]
            t = torch.from_numpy(a)
        return t if t.dtype == torch.bool else t.to(torch.float32 if t.dtype.is_floating_point else torch.int64)

    def _word(self, column, row):
        x = self._other.column(column)[row].as_py()
        return (
            x
            if x is None or isinstance(x, (str, dict)) or (isinstance(x, list) and x and isinstance(x[0], (dict, str)))
            else torch.tensor(x)
        )

    def _shots_of(self, column, rows):
        """pictures as LeRobot gives them; rows that need the same keyframe are decoded together"""
        from PIL import Image

        p = self._pictures
        rows = [int(r) for r in rows]
        blocks = {}
        got = {}
        for r in sorted(set(rows)):
            e = int(np.searchsorted(self._ends, r, side="right"))
            i = r - int(self._starts[e])
            blocks.setdefault((e, i // p.gop), []).append((i, r))
        for (e, _), at in blocks.items():
            if p.kind(column, e) in ("bytes", "webp"):
                for i, r in at:
                    got[r] = pil_to_chw_tensor(p.picture(column, e, i))
            else:
                lo = at[0][0]
                x = p.frames(column, e, lo, at[-1][0] - lo + 1)
                for i, r in at:
                    got[r] = pil_to_chw_tensor(Image.fromarray(x[i - lo]))
        return [got[r] for r in rows]

    def _any(self, column, rows):
        return self._shots_of(column, rows) if column in self._shots else [self._word(column, int(r)) for r in rows]

    def get_items(self, indices):
        if not len(indices):
            return []
        n = len(indices)
        i = np.asarray(indices, np.int64)
        i = np.where(i < 0, i + len(self._rows), i)
        if i.min() < 0 or i.max() >= len(self._rows):
            raise IndexError("index outside the dataset")
        rows = self._rows[i]
        ep = np.searchsorted(self._ends, rows, side="right")
        items = [{} for _ in range(n)]
        delta = self.delta_indices or {}
        for c in self._plain:
            if c not in delta:
                for it, v in zip(items, self._numeric(c, rows).unbind(0)):
                    it[c] = v
        shots = [c for c in self._shots if c not in self._ready]
        for c in (
            self._ready
        ):  # features of the frozen vision model instead of pictures: 1 x tokens x width, or steps x 1 x tokens x width
            at = (
                np.array(
                    [
                        delta_window(int(r), delta[c], int(self._starts[e]), int(self._ends[e]))[0]
                        for r, e in zip(rows, ep)
                    ],
                    np.int64,
                )
                if c in delta
                else rows
            )
            for it, v in zip(items, self.features.rows(c, at.ravel())[:, None].unflatten(0, at.shape).unbind(0)):
                it[c] = v
        for c in self._words + shots:
            if c not in delta:
                for it, v in zip(items, self._any(c, rows)):
                    it[c] = v
        q = [{} for _ in range(n)]
        for c, d in delta.items():
            w = [delta_window(int(r), d, int(self._starts[e]), int(self._ends[e])) for r, e in zip(rows, ep)]
            for it, k, (x, pad) in zip(items, q, w):
                k[c] = x
                it[f"{c}_is_pad"] = pad
            if c in self._meta.video_keys or c in self._ready:
                continue
            at = np.array([x for x, _ in w], np.int64)
            for it, v in zip(
                items,
                self._numeric(c, at.ravel()).unflatten(0, at.shape).unbind(0)
                if c in self._plain
                else [torch.stack(x) for x in _split(self._any(c, at.ravel()), at.shape[1])],
            ):
                it[c] = v
        films = [c for c in self._meta.video_keys if c not in self._ready]
        if films:
            for it, k, r, e in zip(items, q, rows, ep):
                ts = {c: self._numeric("timestamp", np.asarray(k.get(c, [r]), np.int64)).tolist() for c in films}
                it.update(self._query_videos(ts, int(e)))
        for it in items:
            apply_rgb_transforms(it, self._image_transforms, self._meta.camera_keys, self._meta.depth_keys)
            convert_image_depth_units(it, self._image_depth_units, self._depth_output_unit)
            it["task"] = task_name(self._meta.tasks, it["task_index"])
        return items

    def _query_videos(self, query_timestamps, ep_idx):
        own = {k: str(self._meta.get_video_file_path(ep_idx, k)).replace("\\", "/") for k in query_timestamps}
        out = super()._query_videos({k: v for k, v in query_timestamps.items() if own[k] not in self._coded}, ep_idx)
        for k, p in own.items():
            if p not in self._coded:
                continue
            v = self._videos.get(p) or self._videos.setdefault(p, VideoReader(self.root / self._coded[p]))
            base = self._meta.episodes[ep_idx][f"videos/{k}/from_timestamp"]
            depth = k in self._meta.depth_keys
            got = {}
            want = np.array([base + t for t in query_timestamps[k]])
            times = v.times
            at = np.clip(np.searchsorted(times, want), 1, max(len(times) - 1, 1))
            at = np.minimum(
                np.where(want - times[at - 1] <= times[np.minimum(at, len(times) - 1)] - want, at - 1, at),
                len(times) - 1,
            )
            if np.abs(times[at] - want).max() > self._tolerance_s:
                raise FrameTimestampError(f"{p}: no frame at {want.tolist()} within {self._tolerance_s} s")
            lo, hi = int(at.min()), int(at.max())
            for j, planes in zip(range(lo, hi + 1), v._each(lo, hi - lo + 1)):
                if j in at:
                    got[j] = frame_of(v.info, planes, "gray12le" if depth else "rgb24")
            x = torch.stack(
                [
                    torch.from_numpy(got[int(j)])[None] if depth else torch.from_numpy(got[int(j)]).permute(2, 0, 1)
                    for j in at
                ]
            )
            x = normalize_rgb_frames(x, self._return_uint8 or depth)
            out[k] = (
                dequantize_depth_frames(x, self._depth_encoder_configs[k], self._depth_output_unit) if depth else x
            ).squeeze(0)
        return out


DATASET_READER = PackedReader
register_dataset_reader(FORMAT, __name__)
