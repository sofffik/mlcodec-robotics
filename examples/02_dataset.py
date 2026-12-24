"""Realistic: pack a public LeRobot dataset with one call, look for damaged episodes, get the dataset back.

Goal      see what `pack` does to every part of a real dataset, and that nothing is lost
Input     lerobot/pusht_image from the Hugging Face Hub (32 MB, 206 episodes, pictures as PNG); downloaded on the first run
Command   python examples/02_dataset.py [FOLDER]        FOLDER: where the data goes; default: a temporary folder
Runtime   about a minute after the download
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

from mlcodec_robotics import Reader, pack, unpack
from mlcodec_robotics.quality import check


def run(folder):
    original, packed, again = folder / "pusht_image", folder / "packed", folder / "again"
    snapshot_download("lerobot/pusht_image", repo_type="dataset", local_dir=original)

    report = pack(original, packed)  # reads its own work back before it returns
    print(f"{report['size']:,} -> {report['packed']:,} bytes ({100 * report['packed'] / report['size']:.0f} %)")
    for part, name in report["tables"].items():
        print(f"  {part:9s} {name:16s} {(packed / 'mrob' / name).stat().st_size:>12,} bytes")

    with Reader(packed / "mrob" / "numbers.mrob") as r:
        print("columns:", ", ".join(r.columns))

    findings = check(packed)
    print(f"{len({f.episode for f in findings} - {-1})} episodes to look at")

    unpack(packed, again)
    for file in sorted((original / "data").rglob("*.parquet")):
        a, b = pq.read_table(file), pq.read_table(again / file.relative_to(original))
        for name in ("observation.state", "action", "timestamp"):
            x, y = (np.array(t[name].to_pylist()) for t in (a, b))
            assert np.array_equal(x, y), name
    print("numbers of the unpacked dataset are identical")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(Path(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            run(Path(tmp))
