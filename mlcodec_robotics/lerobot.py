"""The data parquet files of a LeRobot dataset (v2.x and v3 layouts) to one `.mrob` file and back.

Values are bit-identical after `restore`; the parquet BYTES are not (row groups, encodings, compression and writer
version may differ). Videos and `meta/` are neither read nor written. Everything is held in memory while converting.
Copyright (c) 2026 Sofia Budman.
"""

import base64
import json
import os
import re
import warnings
from pathlib import Path, PurePosixPath

import numpy as np

from .container import Reader, write


def _pyarrow():
    try:
        import pyarrow
        import pyarrow.compute
        import pyarrow.parquet
    except ImportError as e:
        raise ImportError("pyarrow is needed for LeRobot datasets: pip install pyarrow") from e
    return pyarrow


def _natural(path):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", path)]


def _is_list(pa, t):
    return pa.types.is_fixed_size_list(t) or pa.types.is_list(t) or pa.types.is_large_list(t)


def _numeric(pa, t):
    return pa.types.is_boolean(t) or pa.types.is_integer(t) or pa.types.is_float32(t) or pa.types.is_float64(t)


def _values(pa, column, name):
    """a numeric column as numpy (1-D, or 2-D for lists of one length); None when the column is of another kind"""
    t = column.type
    if not (_numeric(pa, t) or (_is_list(pa, t) and _numeric(pa, t.value_type))):
        return None
    a = column.combine_chunks()
    if a.null_count:
        raise ValueError(f"column {name!r} has nulls")
    if not _is_list(pa, t):
        return a.to_numpy(zero_copy_only=False)
    flat = a.flatten()
    if flat.null_count:
        raise ValueError(f"column {name!r} has nulls")
    lengths = pa.compute.list_value_length(a).to_numpy(zero_copy_only=False)
    if pa.types.is_fixed_size_list(t):
        width = t.list_size
    else:
        width = int(lengths[0]) if len(a) else 0
    if width < 1 or np.any(lengths != width):
        return None  # empty or varying lengths
    return flat.to_numpy(zero_copy_only=False).reshape(len(a), width)


def _load(dataset_dir):
    """files [(relative path, rows, schema)], column names, {name: array over all rows}, [names of other columns]"""
    pa = _pyarrow()
    root = Path(dataset_dir)
    paths = sorted((p.relative_to(root).as_posix() for p in (root / "data").rglob("*.parquet")), key=_natural)
    if not paths:
        raise ValueError(f"no parquet files under {root / 'data'}")
    files, names, parts, other = [], None, {}, []
    for rel in paths:
        file = pa.parquet.ParquetFile(root / rel)
        schema = file.schema_arrow
        if names is None:
            names, types = schema.names, schema.types
            if len(set(names)) != len(names):
                raise ValueError(f"{rel}: duplicate column names")
            # columns that can never be stored (pictures, strings) are not even read
            other = [
                n
                for n, t in zip(names, types)
                if not (_numeric(pa, t) or (_is_list(pa, t) and _numeric(pa, t.value_type)))
            ]
        elif schema.names != names or schema.types != types:
            raise ValueError(f"{rel}: columns or types differ from {paths[0]}")
        table = file.read(columns=[n for n in names if n not in other])
        files.append((rel, file.metadata.num_rows, schema))
        for name in names:
            if name in other:
                continue
            if not table.num_rows:
                continue
            v = _values(pa, table.column(name), name)
            if v is None or (name in parts and v.shape[1:] != parts[name][0].shape[1:]):
                other.append(name)
                parts.pop(name, None)
            else:
                parts.setdefault(name, []).append(v)
    if not sum(n for _, n, _ in files):
        raise ValueError("the dataset has no rows")
    data = {name: np.concatenate(parts[name]) for name in names if name in parts}
    return files, names, data, [n for n in names if n in other]


def compress(
    dataset_dir: str | os.PathLike, out_file: str | os.PathLike, skip_other: bool = False, max_block_rows: int = 4096
) -> None:
    """Write the numeric scalar and fixed-length list columns of `dataset_dir/data` to `out_file`.

    Other columns (strings, images, nested or varying-length lists, ...) raise ValueError, unless `skip_other=True`:
    then they are left out, listed in meta["skipped_columns"], and a warning names them. They are NOT in the file.
    Nulls raise ValueError. After `restore` the values are bit-identical; the parquet bytes are not.
    """
    files, names, data, other = _load(dataset_dir)
    if other and not skip_other:
        raise ValueError(f"columns that cannot be stored: {', '.join(other)} (skip_other=True leaves them out)")
    if other:
        warnings.warn(f"columns NOT stored in {out_file}: {', '.join(other)}", stacklevel=2)
    ids = data.get("episode_index")
    if ids is None or ids.ndim != 1 or ids.dtype.kind not in "iu":
        raise ValueError("the data needs an integer column 'episode_index'")
    schemas, rows = [], []
    for rel, n, schema in files:
        s = base64.b64encode(schema.serialize().to_pybytes()).decode()
        if s not in schemas:
            schemas.append(s)
        rows.append([rel, n, schemas.index(s)])
    meta = {
        "skipped_columns": other,
        "lerobot": {
            "files": rows,
            "schemas": schemas,
            "columns": names,
            "arrow_types": {f.name: str(f.type) for f in files[0][2]},
        },
    }
    write(out_file, data, ids, max_block_rows=max_block_rows, meta=meta)


def _schema(pa, encoded):
    return pa.ipc.read_schema(pa.py_buffer(base64.b64decode(encoded)))


def _without(pa, schema, skipped):
    """drop skipped columns from the schema and from the Hugging Face feature list stored with it"""
    if not skipped:
        return schema
    md = dict(schema.metadata or {})
    if b"huggingface" in md:
        hf = json.loads(md[b"huggingface"])
        for name in skipped:
            hf.get("info", {}).get("features", {}).pop(name, None)
        md[b"huggingface"] = json.dumps(hf).encode()
    return pa.schema([f for f in schema if f.name not in skipped], metadata=md or None)


def _arrow(pa, a, t):
    if not _is_list(pa, t):
        return pa.array(a, type=t)
    width = a.shape[1]
    flat = pa.array(a.reshape(-1), type=t.value_type)
    if pa.types.is_fixed_size_list(t):
        return pa.FixedSizeListArray.from_arrays(flat, type=t)
    large = pa.types.is_large_list(t)
    offsets = pa.array(np.arange(len(a) + 1) * width, type=pa.int64() if large else pa.int32())
    return (pa.LargeListArray if large else pa.ListArray).from_arrays(offsets, flat, type=t)


def _targets(out_dir, files):
    out = Path(out_dir)
    targets = []
    for rel, _, _ in files:
        p = PurePosixPath(rel)
        if (
            p.is_absolute()
            or ".." in p.parts
            or "\\" in rel
            or ":" in rel
            or p.parts[:1] != ("data",)
            or p.suffix != ".parquet"
        ):
            raise ValueError(f"unsafe file name in the container: {rel!r}")
        targets.append(out / rel)
    return targets


def _lerobot_meta(reader):
    info = reader.meta.get("lerobot") if isinstance(reader.meta, dict) else None
    if info is None:
        raise ValueError("this .mrob file was not made from a LeRobot dataset")
    return info


def restore(
    mrob_file: str | os.PathLike,
    out_dir: str | os.PathLike,
    overwrite: bool = False,
    frames: str | os.PathLike | None = None,
    other: str | os.PathLike | None = None,
) -> None:
    """Write the parquet files back under `out_dir`, with the same names, row split, arrow types and values.

    Values are bit-identical; the parquet bytes are not. Columns skipped by `compress` are absent. Existing files are
    not replaced unless `overwrite=True`. Videos and meta/ are not written. frames: the file made by `compress_frames`;
    its pictures go back into their columns, those coded with DCXV as PNG with the same pixels (not the same bytes). other: a parquet file with skipped columns, all rows.
    """
    pa = _pyarrow()
    with Reader(mrob_file) as r:
        info = _lerobot_meta(r)
        pictures = None
        if frames is not None:
            from .frames import FrameReader

            pictures = FrameReader(frames)
            if any(
                [(e, pictures.length(c, e)) for e in pictures.episodes(c)] != [(e, r.length(e)) for e in r.episodes]
                for c in pictures.columns
            ):
                pictures.close()
                raise ValueError("the two files hold different episodes")
        cams = pictures.columns if pictures else []
        extra = pa.parquet.read_table(other) if other is not None else None
        if extra is not None and extra.num_rows != r.rows:
            raise ValueError("the file of other columns has another number of rows")
        more = extra.column_names if extra is not None else []
        row = 0
        skipped = [c for c in r.meta.get("skipped_columns", []) if c not in cams and c not in more]
        if skipped:
            warnings.warn(f"columns not in this file and not restored: {', '.join(skipped)}", stacklevel=2)
        targets = _targets(out_dir, info["files"])
        if not overwrite:
            for t in targets:
                if t.exists():
                    raise FileExistsError(f"{t} exists")
        schemas = [_without(pa, _schema(pa, s), skipped) for s in info["schemas"]]
        pending, numbers, at = iter(r.episodes), r.load(), 0
        held, have = [], 0
        for target, (_, n, k) in zip(targets, info["files"]):
            while have < n:
                ep = next(pending)
                e = {c: a[at : at + r.length(ep)] for c, a in numbers.items()}
                at += r.length(ep)
                for c in cams:
                    b, p = pictures.pictures(c, ep)  # type: ignore[union-attr]
                    e[c] = np.empty(len(b), object)
                    e[c][:] = [{"bytes": x, "path": y} for x, y in zip(b, p)]
                held.append(e)
                have += len(e["episode_index"])
            schema = schemas[k]
            arrays = []
            rest = {}
            for field in schema:
                if field.name in more:
                    arrays.append(extra.column(field.name).slice(row, n).cast(field.type))  # type: ignore[union-attr]
                    continue
                whole = (
                    np.concatenate([e[field.name] for e in held])
                    if held
                    else np.empty(0, object)
                    if field.name in cams
                    else np.empty((0, r.schema[field.name][1])[: r.schema[field.name][2]], r.schema[field.name][0])
                )
                arrays.append(
                    pa.array(whole[:n].tolist(), type=field.type)
                    if field.name in cams
                    else _arrow(pa, whole[:n], field.type)
                )
                rest[field.name] = whole[n:]
            target.parent.mkdir(parents=True, exist_ok=True)
            pa.parquet.write_table(pa.Table.from_arrays(arrays, schema=schema), target)
            row += n
            have -= n
            held = [rest] if have else []
        if pictures:
            pictures.close()


def verify(dataset_dir: str | os.PathLike, mrob_file: str | os.PathLike) -> dict:
    """Compare every stored value of the dataset with the file, bit for bit.

    Returns {"files", "rows", "columns", "skipped_columns"}; skipped columns are not compared. ValueError on any
    difference.
    """
    pa = _pyarrow()
    files, names, data, other = _load(dataset_dir)
    with Reader(mrob_file) as r:
        info = _lerobot_meta(r)
        skipped = r.meta.get("skipped_columns", [])
        if [[rel, n] for rel, n, _ in files] != [f[:2] for f in info["files"]]:
            raise ValueError("data files or their row counts differ")
        if names != info["columns"] or other != skipped or list(data) != r.columns:
            raise ValueError("columns differ")
        for (rel, _, schema), (_, _, k) in zip(files, info["files"]):
            stored = _schema(pa, info["schemas"][k])
            if schema.names != stored.names or schema.types != stored.types:
                raise ValueError(f"{rel}: arrow types differ")
        whole = r.load()
        for name, a in data.items():
            b = whole[name]
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                raise ValueError(f"column {name!r} differs")
        ids = data["episode_index"]
        want = np.repeat(np.array(r.episodes, np.int64), [r.length(ep) for ep in r.episodes])
        if not np.array_equal(ids.astype(np.int64), want):
            raise ValueError("episodes differ")
    return {"files": len(files), "rows": len(ids), "columns": list(data), "skipped_columns": skipped}
