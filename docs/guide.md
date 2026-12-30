# Guide: from a dataset to a trained policy

You need a dataset in the LeRobot format (v2.x or v3) in a local folder and Python 3.12 or later. On Python 3.10 and 3.11 everything works but training,
because LeRobot itself needs 3.12.

## 1. Install

    python -m venv robots && source robots/bin/activate        # Windows: robots\Scripts\activate
    pip install git+https://github.com/sofffik/mlcodec-robotics

This installs LeRobot 0.7.1 or later with its training and SmolVLA parts, PyTorch, PyArrow, Pillow and PyAV,
and compiles the package's small C libraries. No compiler is needed: without gcc or clang the build uses the package `ziglang`, which pip fetches by itself. For numbers only, without 6 GB of PyTorch and LeRobot:

    pip install numpy pyarrow huggingface-hub
    pip install --no-deps git+https://github.com/sofffik/mlcodec-robotics

## 2. Get a dataset

    python -c "from huggingface_hub import snapshot_download as d; d('lerobot/svla_so101_pickplace', repo_type='dataset', local_dir='my_dataset')"

## 3. How do I find damaged episodes before training?

    python -m mlcodec_robotics check my_dataset

prints one line for every finding and a list of episodes to look at. Look at them; a finding is not a proof. At least 8 episodes are needed, because episodes are
compared with each other. What is found and what is missed: [benchmarks](../benchmarks/README.md#damaged-episodes).

## 4. How do I compress a LeRobot dataset without loss?

    python -m mlcodec_robotics pack my_dataset packed

The command looks at every part, picks its coder, reads the result back, compares it, and prints what it did and why. The packed folder is a LeRobot dataset itself.
The original comes back with `python -m mlcodec_robotics unpack packed my_dataset_again`: files that were copied are the same byte for byte; Parquet files have
the same values, types and row split, and pictures the same pixels, but not the same file bytes.

## 5. How do I train on the packed folder?

With LeRobot's script, all options unchanged:

    python -m mlcodec_robotics train --dataset.root=packed --dataset.repo_id=me/my_dataset --policy.type=act --policy.push_to_hub=false

In your own code one import is enough ([example 3](../examples/03_lerobot.py)):

```python
import mlcodec_robotics.storage
from lerobot.datasets.lerobot_dataset import LeRobotDataset

data = LeRobotDataset("me/my_dataset", root="packed")
```

## 6. How do I make SmolVLA training faster?

    python -m mlcodec_robotics features packed --policy lerobot/smolvla_base --batch-size 64 --workers 8
    python -m mlcodec_robotics train --dataset.root=packed --dataset.repo_id=me/my_dataset --policy.path=lerobot/smolvla_base \
        --policy.push_to_hub=false --batch_size=64 \
        --rename_map='{"observation.images.up": "observation.images.camera1", "observation.images.side": "observation.images.camera2"}'

`--policy` must name the model that training starts from. `--rename_map` is LeRobot's option: it maps the cameras of your dataset to those of `smolvla_base`.

**Is it worth it for me?** `features` runs the vision model once over every frame. On an L4 with two cameras it took 220 s for 11,939 frames, and each later step at batch 64
saved 1.56 s, so it paid off after about 141 steps, less than one epoch. Disk: 122,880 bytes for each frame and camera.

**Still faster, for more disk: `keys`.** The frozen language model can be stored as well, rounded to 2 bits for each number on average (0.35 MB a frame with two cameras and 0.2 GB of tables: 4.4 GB for svla_so101). This is the only
part of the package that rounds; [theory](theory.md#why-the-frozen-part-of-smolvla-can-be-computed-once) shows by how much. Give the same names of the cameras as in training:

    python -m mlcodec_robotics keys packed --policy lerobot/smolvla_base --rename_map '{"observation.images.up": "observation.images.camera1", "observation.images.side": "observation.images.camera2"}'

`train` then takes the keys by itself. On an L4 a step took 0.23 s instead of 0.34 with features; against them the 109 s of preparation pay off after about 965 steps, so use it for long runs. `--bits 1` halves the disk space and `--bits 3` takes half as much again; the step stays as fast with 1, and the gradient is off by 1.0 to 2.2 % with 1 bit, 0.7 to 1.1 % with 2 and 0.6 to 1.0 % with 3. They belong to one policy, one order of the cameras, one text for each task and one version of LeRobot; with anything else training stops with a message.

Leave `features` out when you use random image augmentation or train the vision model. `train` then still skips the gradients of the frozen part, which
saves memory (14.4 to 6.2 GB) and some time at large batches (1.91 to 1.32 s), and costs about 4 % of time at batch 8. `train --plain ...` switches everything off.

## 7. Numbers without LeRobot

Any arrays with an episode number for each row can be stored ([example 1](../examples/01_numbers.py)):

```python
from mlcodec_robotics import Reader, write

write("arm.mrob", {"state": state, "action": action}, episode_ids)
with Reader("arm.mrob") as r:
    part = r.window(r.episodes[0], start=0, length=16)
    everything = r.load()
```

## Troubleshooting

| Message or symptom | Reason and remedy |
|---|---|
| `'repo_id' argument missing` from `train` | LeRobot wants to upload the policy: add `--policy.push_to_hub=false` |
| `kept: ... null` in the output of `pack` | One null in a numeric column leaves all Parquet files as they are. Fill it to compress the numbers |
| `columns that cannot be stored: ...` from `compress` | Text and lists of changing length are not numbers. Use `pack`, which keeps them, or `--skip-other` to leave them out |
| `at least 8 episodes of 8 rows are needed` from `check` | The dataset is too small to know what is usual |
| `... is not empty` from `pack` or `unpack` | Both write only into a new or empty folder. Name another one |
| `the stored features come from another vision model or picture size` | Features fit one model. Run `features ... --overwrite` with the policy that you train |
| `random changes of the pictures are on: the stored features are not used` | A stored result cannot hold a random picture. Training goes on at the slower speed; turn augmentation off to use the features |
| `the stored keys were made with ...` | Keys fit one text for each task and one order of the cameras. Run `keys ... --overwrite` with the `--rename_map` of your training, or delete `mrob/keys` |
| `packed folders are read from a local disk` | Download the folder first and pass `root` |
| LeRobot stops because camera names do not match | Pass `--rename_map`, as in step 6 |
| A loader with workers hangs or starts again and again on Windows or macOS | Put the code that starts it under `if __name__ == "__main__":` |
| `No module named lerobot` on Python 3.10 or 3.11 | LeRobot 0.7 needs Python 3.12 |
