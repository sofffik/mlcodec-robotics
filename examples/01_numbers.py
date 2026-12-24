"""Minimal: store joint angles and commands of many episodes in one file and read a window back, bit for bit.

Goal      see the size and the random access without any dataset at hand
Input     none; a small robot arm is simulated here (200 episodes, 6 joints, 30 Hz, a 12-bit encoder)
Command   python examples/01_numbers.py
Runtime   a few seconds
"""

import os
import tempfile

import numpy as np

from mlcodec_robotics import Reader, write

rng = np.random.default_rng(0)
states, actions, episode_ids = [], [], []
for episode in range(200):
    rows = int(rng.integers(150, 300))
    target = np.cumsum(np.cumsum(rng.normal(size=(rows + 3, 6)), 0) * 0.02, 0)  # smooth commands
    step = 360 / 4096  # what a 12-bit encoder can tell apart
    actions.append((np.round(target[3:] / step) * step).astype(np.float32))
    states.append((np.round(target[:-3] / step + rng.normal(size=(rows, 6)) * 0.3) * step).astype(np.float32))
    episode_ids.append(np.full(rows, episode))
columns = {"observation.state": np.concatenate(states), "action": np.concatenate(actions)}

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "arm.mrob")
    write(path, columns, np.concatenate(episode_ids))
    raw, packed = sum(a.nbytes for a in columns.values()), os.path.getsize(path)
    print(f"raw {raw:,} bytes -> {packed:,} bytes ({100 * packed / raw:.1f} %)")

    with Reader(path) as r:
        window = r.window(r.episodes[17], start=40, length=16)  # only this block is decoded
        print("one window:", {name: a.shape for name, a in window.items()})
        everything = r.load()  # all episodes, one after another
    for name, a in columns.items():
        assert everything[name].dtype == a.dtype and everything[name].tobytes() == a.tobytes()
        assert np.array_equal(window[name], states[17][40:56] if name == "observation.state" else actions[17][40:56])
    print("every value came back bit for bit")
