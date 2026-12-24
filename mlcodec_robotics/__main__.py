"""python -m mlcodec_robotics pack DIR DIR | unpack DIR DIR | compress DIR FILE | restore FILE DIR | verify DIR FILE | info FILE | frames DIR FILE | verify-frames DIR FILE | check DIR"""

import argparse
import json
import os
import sys
import warnings

from . import __version__


def _info(path):
    from .container import Reader

    with Reader(path) as r:
        print(f"file      {path} ({os.path.getsize(path)} bytes)")
        print(f"episodes  {len(r.episodes)}")
        print(f"rows      {r.rows}")
        for name, (dtype, width, ndim) in r.schema.items():
            print(f"column    {name}  {dtype.name}" + (f" x {width}" if ndim == 2 else ""))
        for name in r.meta.get("skipped_columns", []) if isinstance(r.meta, dict) else []:
            print(f"skipped   {name}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m mlcodec_robotics")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack", help="a whole LeRobot dataset -> a new folder; looks at every part and picks its coder")
    p.add_argument("dir")
    p.add_argument("out")
    p.add_argument("--gop", type=int, default=10, help="a keyframe every so many frames")
    p = sub.add_parser("unpack", help="a packed folder -> the dataset")
    p.add_argument("dir")
    p.add_argument("out")
    p = sub.add_parser("compress", help="LeRobot dataset directory -> .mrob file")
    p.add_argument("dir")
    p.add_argument("file")
    p.add_argument("--skip-other", action="store_true", help="leave out columns that cannot be stored")
    p = sub.add_parser("restore", help=".mrob file -> parquet files")
    p.add_argument("file")
    p.add_argument("dir")
    p.add_argument("--overwrite", action="store_true", help="replace existing files")
    p.add_argument("--frames", help="file made by `frames`: its pictures go back too")
    p = sub.add_parser("frames", help="picture columns of a LeRobot dataset -> one file, without loss")
    p.add_argument("dir")
    p.add_argument("file")
    p.add_argument(
        "--gop",
        type=int,
        help="code them as a video with a keyframe every so many frames: for storage, slow to read; default: every picture alone",
    )
    p = sub.add_parser("verify-frames", help="compare the pictures of a dataset with a frame file, pixel by pixel")
    p.add_argument("dir")
    p.add_argument("file")
    p = sub.add_parser("verify", help="compare a dataset with a .mrob file, value by value")
    p.add_argument("dir")
    p.add_argument("file")
    p = sub.add_parser(
        "check", help="which episodes look damaged, compared with the others of the same dataset, packed or not"
    )
    p.add_argument("dir")
    p.add_argument("--json", help="write the findings to this file too")
    p = sub.add_parser("info", help="what a .mrob file holds")
    p.add_argument("file")
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["train"]:  # everything after it is LeRobot's
        import mlcodec_robotics.storage  # noqa: F401  registers the format with LeRobot
        from .frozen import train

        train(argv[1:])
        return 0
    sub.add_parser(
        "train",
        help="LeRobot's own training script, which can then read packed folders and trains SmolVLA without repeating the frozen part; same options (--plain first: only reads packed folders)",
    )
    p = sub.add_parser(
        "features",
        help="run the frozen vision model of a SmolVLA policy over all pictures of a packed folder once; `train` then reads the result",
    )
    p.add_argument("dir")
    p.add_argument("--policy", required=True, help="name or folder of the policy that training starts from")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser(
        "keys",
        help="run SmolVLA's whole frozen part over a packed folder once and keep its keys and values, rounded to about 2 bits a number; `train` then reads the result",
    )
    p.add_argument("dir")
    p.add_argument("--policy", required=True, help="name or folder of the policy that training starts from")
    p.add_argument(
        "--bits", type=float, default=2, help="for each number on average (2): more is closer to the exact ones"
    )
    p.add_argument(
        "--rename_map", type=json.loads, default={}, help="names of the cameras, as given to LeRobot's training"
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    warnings.showwarning = lambda message, *_, **__: print(f"warning: {message}", file=sys.stderr)
    try:
        if a.cmd == "info":
            _info(a.file)
        elif a.cmd == "features":
            from .frozen import write_features

            write_features(a.dir, a.policy, a.batch_size, a.device, a.workers, a.overwrite)
        elif a.cmd == "keys":
            from .keys import write_keys

            write_keys(a.dir, a.policy, a.bits, a.rename_map, a.batch_size, a.device, a.workers, a.overwrite)
        elif a.cmd == "pack":
            from .dataset import pack

            m = pack(a.dir, a.out, gop=a.gop)
            why = {}
            for d in m["files"]:
                n = why.setdefault((d["how"], d["why"]), [0, 0, 0])
                n[0] += 1
                n[1] += d["size"]
                n[2] += d.get("packed", 0)
            for (how, w), (n, x, y) in why.items():
                print(f"{how:6s} {n:6d} files {x:14,d} bytes" + (f" -> {y:,d}" if how == "video" else "") + f"   {w}")
            for k, n in (m["tables"] or {}).items():
                size = os.path.getsize(os.path.join(a.out, "mrob", n))
                print(f"{k:9s} -> {n} {size:,d} bytes")
            if m["left_out"]:
                print(f"left out: {', '.join(m['left_out'])}")
            print(f"in all {m['size']:,d} -> {m['packed']:,d} bytes; everything was read back and compared")
        elif a.cmd == "unpack":
            from .dataset import unpack

            print(f"unpacked {len(unpack(a.dir, a.out)['files'])} files to {a.out}")
        elif a.cmd == "check":
            from .quality import check

            F = check(a.dir)
            bad = sorted({f.episode for f in F} - {-1})
            for f in F:
                print(f)
            print(
                f"{len(bad)} episodes to look at"
                + (f": {bad}" if bad else "")
                + "; a finding is a reason to look, not a proof"
            )
            if a.json:
                with open(a.json, "w", encoding="utf8") as o:
                    json.dump({"episodes": bad, "findings": [f._asdict() for f in F]}, o, indent=1)
        elif a.cmd == "frames":
            from .frames import compress_frames

            s = compress_frames(a.dir, a.file, gop=a.gop)
            print(f"pictures: {s['shipped']} -> {s['stored']} bytes")
        elif a.cmd == "verify-frames":
            from .frames import verify_frames

            print(f"identical: {verify_frames(a.dir, a.file)} pictures")
        else:
            from . import lerobot

            if a.cmd == "compress":
                lerobot.compress(a.dir, a.file, skip_other=a.skip_other)
                print(f"wrote {a.file} ({os.path.getsize(a.file)} bytes)")
            elif a.cmd == "restore":
                lerobot.restore(a.file, a.dir, overwrite=a.overwrite, frames=a.frames)
                print(f"restored to {a.dir}")
            else:
                s = lerobot.verify(a.dir, a.file)
                print(f"identical: {s['rows']} rows, {len(s['columns'])} columns, {s['files']} files")
                if s["skipped_columns"]:
                    print(f"not compared (skipped): {', '.join(s['skipped_columns'])}")
    except (OSError, ValueError, TypeError, ImportError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
