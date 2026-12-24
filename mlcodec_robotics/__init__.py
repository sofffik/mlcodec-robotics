"""Lossless storage of the numeric columns of robot datasets. Copyright (c) 2026 Sofia Budman."""

import importlib

__version__ = "0.1.0"

_EXPORTS = {
    "write": "container",
    "Reader": "container",
    "compress": "lerobot",
    "restore": "lerobot",
    "verify": "lerobot",
    "EpisodeWindows": "torch_data",
    "compress_frames": "frames",
    "verify_frames": "frames",
    "FrameReader": "frames",
    "pack": "dataset",
    "unpack": "dataset",
    "VideoReader": "video",
    "recode": "video",
    "restore_video": "video",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    """imported on first use, so that torch and pyarrow are needed only by those who use them"""
    if name in _EXPORTS:
        return getattr(importlib.import_module("." + _EXPORTS[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
