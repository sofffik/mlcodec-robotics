"""A whole LeRobot dataset, packed with one command: every part is looked at first and gets the coder that suits it.
Copyright (c) 2026 Sofia Budman.

    pack("my_dataset", "packed")             # prints nothing; returns what was done to every file and why
    unpack("packed", "my_dataset_again")

- numbers in the parquet files -> mrob/numbers.mrob; other columns (text, lists of changing length) -> mrob/other.parquet
- pictures in the parquet files -> mrob/pictures.mrof, each alone: lossless WebP, or the 16-bit depth coder, where that is smaller
- video files -> mrob/videos/*.mrov where coding them without loss saves space, else the same file at the same place
- everything else (meta/, README, ...) -> the same file at the same place
mrob/manifest.json lists every file with its size, SHA-256 and the reason. `pack` checks its own work before it returns.

The packed folder is itself a dataset that LeRobot 0.7 can train on, see storage.py. For that meta/info.json names the format, and
meta/stats.json gets the quantiles that policies such as pi0.5 ask for, where they are missing; `unpack` gives both files back as they were.
"""

import base64
import hashlib
import json
import os
import shutil
import tempfile
import warnings
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

import numpy as np

from . import lerobot
from .container import Reader
from .frames import _camera_columns, compress_frames, verify_frames
from .video import recode, restore_video

FOLDER, FORMAT = "mrob", "mrob"
QUANTILES = (0.01, 0.1, 0.5, 0.9, 0.99)
VIDEO = {".mp4", ".mkv", ".avi", ".mov", ".webm"}


def _sha(path):
    with open(path, "rb") as f:
        return (
            hashlib.file_digest(f, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else hashlib.sha256(f.read()).hexdigest()
        )


def _inside(root, rel):
    p = PurePosixPath(rel)
    if p.is_absolute() or ".." in p.parts or "\\" in rel or ":" in rel or not p.parts:
        raise ValueError(f"unsafe file name in the manifest: {rel!r}")
    return Path(root) / rel


@contextmanager
def _new(out):
    """a folder that takes the place of `out` only when everything went well"""
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"{out} is not empty")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=out.name + ".", suffix=".part", dir=out.parent))
    try:
        yield tmp
        if out.exists():
            out.rmdir()
        tmp.chmod(0o755)
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)


def _copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def _other(pa, root, columns, out):
    """the columns that are neither numbers nor pictures, as they are, in one parquet file"""
    w = None
    try:
        for rel in sorted(
            (p.relative_to(root).as_posix() for p in (root / "data").rglob("*.parquet")), key=lerobot._natural
        ):
            t = pa.parquet.read_table(root / rel, columns=columns).select(columns)
            w = w or pa.parquet.ParquetWriter(out, t.schema, compression="zstd", compression_level=19)
            w.write_table(t.cast(w.schema))
    finally:
        if w:
            w.close()
    at = 0
    kept = pa.parquet.read_table(out)
    for rel in sorted(
        (p.relative_to(root).as_posix() for p in (root / "data").rglob("*.parquet")), key=lerobot._natural
    ):
        t = pa.parquet.read_table(root / rel, columns=columns).select(columns)
        k = kept.slice(at, len(t))
        at += len(t)
        if not k.equals(t.cast(k.schema)) and repr(k.to_pylist()) != repr(t.to_pylist()):
            raise RuntimeError(f"{rel}: a text or list column was not kept well")  # repr: nan is equal to itself
    if at != len(kept):
        raise RuntimeError("a text or list column was not kept well")


def _quantiles(stats, reader):
    """`stats` with q01, q10, q50, q90, q99 of every numeric column that has none: exact, over all rows; None when nothing is missing"""
    lack = [
        c for c in reader.columns if isinstance(stats.get(c), dict) and "mean" in stats[c] and "q01" not in stats[c]
    ]
    if not lack:
        return None
    stats = json.loads(json.dumps(stats))
    whole = reader.load(lack)
    for c in lack:
        x = whole[c].astype(np.float64).reshape(-1, max(np.size(stats[c]["mean"]), 1))
        x[~np.isfinite(x)] = np.nan
        if np.isnan(x).all(0).any():
            continue  # a channel without a single number
        q = np.nanquantile(x, QUANTILES, axis=0)
        for k, v in zip(QUANTILES, q):
            stats[c][f"q{int(k * 100):02d}"] = np.reshape(v, np.shape(stats[c]["mean"])).tolist()
    return stats


def _for_lerobot(out, done):
    """name the storage format in meta/info.json, add missing quantiles to meta/stats.json; the original bytes go into the manifest"""
    at = {d["path"]: d for d in done if d["how"] == "copy"}
    new = {}

    def read(k):
        try:
            v = json.loads((out / k).read_text(encoding="utf-8-sig"))
            return v if isinstance(v, dict) else None
        except ValueError:
            return None  # not JSON: stays as it is

    if "meta/info.json" in at and (v := read("meta/info.json")) is not None:
        new["meta/info.json"] = dict(v, storage_format=FORMAT)
    if "meta/stats.json" in at and (v := read("meta/stats.json")) is not None:
        with Reader(out / FOLDER / "numbers.mrob") as r:
            new["meta/stats.json"] = _quantiles(v, r)
    for k, v in new.items():
        if v is None:
            continue
        p = out / k
        at[k].update(
            how="changed",
            original=base64.b64encode(p.read_bytes()).decode(),
            why="names the format for LeRobot" if k.endswith("info.json") else "missing quantiles added",
        )
        p.write_text(json.dumps(v, indent=4), encoding="utf-8")
        at[k]["packed"] = p.stat().st_size


def manifest(packed_dir: str | os.PathLike) -> dict:
    m = json.loads((Path(packed_dir) / FOLDER / "manifest.json").read_text(encoding="utf-8"))
    if m.get("format") != 1:
        raise ValueError("packed by another version")
    return m


def _tables(root, out):
    """the parquet files under data/: numbers, pictures, the rest"""
    pa = lerobot._pyarrow()
    first = next((root / "data").rglob("*.parquet"))
    cams = _camera_columns(pa, pa.parquet.read_schema(first))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lerobot.compress(root, out / "numbers.mrob", skip_other=True)
    skipped = lerobot.verify(root, out / "numbers.mrob")["skipped_columns"]
    parts = {"numbers": "numbers.mrob"}
    if cams:
        compress_frames(root, out / "pictures.mrof")
        verify_frames(root, out / "pictures.mrof")
        parts["pictures"] = "pictures.mrof"
    rest = [c for c in skipped if c not in cams]
    if rest:
        _other(pa, root, rest, out / "other.parquet")
        parts["other"] = "other.parquet"
    return parts


def pack(dataset_dir: str | os.PathLike, out_dir: str | os.PathLike, gop: int = 10) -> dict:
    """Pack `dataset_dir` into the new folder `out_dir`; returns the manifest. gop: a keyframe every so many frames, for videos that hold their pixels exactly."""
    root, final = Path(dataset_dir), Path(out_dir)
    with _new_checked(root, final) as out:
        return _pack(root, out, gop)


@contextmanager
def _new_checked(root, final):
    if not root.is_dir():
        raise ValueError(f"no folder {root}")
    if final.resolve() == root.resolve() or root.resolve() in final.resolve().parents:
        raise ValueError("the packed folder must lie outside the dataset")
    with _new(final) as out:
        yield out


def _pack(root, out, gop):
    everything = sorted(root.rglob("*"))
    hidden = {".git", ".cache"}
    files = [p for p in everything if p.is_file() and not hidden & set(p.relative_to(root).parts)]
    left = sorted({p.relative_to(root).as_posix() for p in everything if p.name in hidden})
    if linked := [p for p in everything if p.is_dir() and p.is_symlink()]:
        raise ValueError(f"linked folders are not followed: {linked[0]}")
    for p in files:
        _inside(out, p.relative_to(root).as_posix())  # a name that could not be unpacked everywhere
    if not files:
        raise ValueError(f"no files under {root}")
    if (root / FOLDER).exists():
        raise ValueError(f"the dataset has a folder {FOLDER} of its own")
    own = out / FOLDER
    own.mkdir(parents=True, exist_ok=True)
    done = []
    tables = {p for p in files if p.relative_to(root).parts[0] == "data" and p.suffix == ".parquet"}
    parts, why = None, ""
    if tables:
        try:
            parts = _tables(root, own)
        except (ValueError, TypeError) as e:  # nulls, no episodes, ...: kept as they are
            why = f"kept: {e}"
            [q.unlink() for q in (own / n for n in ("numbers.mrob", "pictures.mrof", "other.parquet")) if q.exists()]
    for p in files:
        rel = p.relative_to(root).as_posix()
        d = dict(path=rel, size=p.stat().st_size, sha256=_sha(p))
        if p in tables and parts:
            d.update(how="table", why="numbers, pictures and other columns are stored apart")
        else:
            no = why if p in tables else ""
            if p.suffix.lower() in VIDEO:
                q = own / "videos" / (rel + ".mrov")
                q.parent.mkdir(parents=True, exist_ok=True)
                no = recode(p, q, gop=gop)
                if no is None:
                    d.update(how="video", stored=q.relative_to(out).as_posix(), why="smaller without loss")
            if "how" not in d:
                q = out / rel
                _copy(p, q)
                d.update(how="copy", stored=q.relative_to(out).as_posix(), why=no or "not data")
                if _sha(q) != d["sha256"]:
                    raise RuntimeError(f"{rel} was not copied well")
        if "stored" in d:
            d["packed"] = (out / d["stored"]).stat().st_size
        done.append(d)
    for q in sorted((own / "videos").rglob("*"), reverse=True) if (own / "videos").exists() else []:
        if q.is_dir() and not any(q.iterdir()):
            q.rmdir()  # made for a video that stayed as it is
    if parts:
        _for_lerobot(out, done)
    m = dict(
        format=1,
        tables=parts,
        sha256={n: _sha(own / n) for n in (parts or {}).values()},
        left_out=left,
        files=done,
        size=sum(d["size"] for d in done),
        packed=sum(d.get("packed", 0) for d in done) + sum((own / n).stat().st_size for n in (parts or {}).values()),
    )
    (own / "manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    return m


def unpack(packed_dir: str | os.PathLike, out_dir: str | os.PathLike) -> dict:
    """Write the dataset again into the new folder `out_dir`. Copied files come back byte for byte, the others with the same values and pixels."""
    src = Path(packed_dir)
    m = manifest(src)
    own = src / FOLDER
    t = m["tables"]
    for n in (t or {}).values():
        intact(src, m, n)
    with _new(out_dir) as out:
        _unpack(src, own, m, t, out)
    return m


def intact(packed_dir, m, name):
    if _sha(Path(packed_dir) / FOLDER / name) != m["sha256"][name]:
        raise ValueError(f"{name}: damaged")


def _unpack(src, own, m, t, out):
    if t:
        lerobot.restore(
            own / "numbers.mrob",
            out,
            frames=own / "pictures.mrof" if "pictures" in t else None,
            other=own / "other.parquet" if "other" in t else None,
        )
    for d in m["files"]:
        if d["how"] == "table":
            continue
        to = _inside(out, d["path"])
        at = _inside(src, d["stored"])
        to.parent.mkdir(parents=True, exist_ok=True)
        if d["how"] == "video":
            restore_video(at, to)
            continue
        if d["how"] == "changed":
            to.write_bytes(base64.b64decode(d["original"]))
        else:
            _copy(at, to)
        if _sha(to) != d["sha256"]:
            raise ValueError(f"{d['path']}: damaged")
