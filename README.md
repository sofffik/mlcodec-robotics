# mlcodec-robotics

**Train SmolVLA in LeRobot about 5.5 times faster (NVIDIA L4, batch 64), and store robot datasets without losing a bit.**

[![Licence: PolyForm Noncommercial](https://img.shields.io/badge/licence-PolyForm%20Noncommercial-blue.svg)](LICENSE.md)
[![tests](https://github.com/sofffik/mlcodec-robotics/actions/workflows/tests.yml/badge.svg)](https://github.com/sofffik/mlcodec-robotics/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Linux, Windows](https://img.shields.io/badge/system-Linux%20%7C%20Windows-blue.svg)

[Guide](docs/guide.md) · [Examples](examples/README.md) · [Use cases](docs/use-cases.md) · [Questions](docs/faq.md) · [Theory](docs/theory.md) · [Reference](docs/reference.md) · [Benchmarks](benchmarks/README.md) · [Changelog](CHANGELOG.md)

mlcodec-robotics is a Python package for people who train robot policies with [LeRobot](https://github.com/huggingface/lerobot). It makes
SmolVLA fine-tuning about 5.5 times faster by computing the frozen vision model once, or 8.3 times with the frozen language model stored as well (rounded). In a [simulator test](benchmarks/README.md#success-in-the-simulator) the policies
trained in both ways succeeded about as often as LeRobot's own, not worse by more than 10 points. It also compresses LeRobot datasets without
loss: every number and every pixel comes back bit for bit, and training reads the compressed folder directly.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/training-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/training-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/training-dark.svg">
  <img src="docs/images/training-light.svg" width="880" alt="Animation at measured speed. LeRobot decodes video and runs the vision model, the language model and the action expert in every SmolVLA training step: 1.91 seconds a step and 14.4 GB on the card. With stored features 0.35 seconds and 5.4 GB, with stored keys 0.23 seconds.">
</picture>

## Key results

| | Before | With this package | Conditions |
|---|---:|---:|---|
| SmolVLA training step, stored features | 1.91 s | **0.35 s** | NVIDIA L4, batch 64, 2 cameras, LeRobot's own script, one run of 200 steps |
| the same, stored keys | 1.91 s | **0.23 s** | a second run on the same kind of machine, where features took 0.34 s again; 5.9 GB on the card, 4.4 GB of disk for a dataset of 86 MB; the keys are rounded to 2 bits |
| Success of the trained policy, LIBERO-Object simulator | 90.5 % | **91.7 %** features, **92.0 %** keys | mean of two trainings each, 500 episodes a training; the differences are within chance: not worse by more than 10 points, a margin of 5 is not shown |
| GPU memory of that training | 14.4 GB | **5.4 GB** | the same runs; the printed losses are equal |
| Numbers of a dataset (joint angles, commands, forces) | best rival | **0.6 to 80 % smaller on 12 of 12 public sets**, 5 % or less on two | every episode readable alone |
| Camera pictures kept as PNG | PNG | **27 to 59 % smaller** on 20 cameras | at most 100 frames of two episodes each; lossless WebP, which is not ours |

Raw output, commands, hardware and the rivals' settings: [benchmarks/README.md](benchmarks/README.md).

## Quickstart

Python 3.12 or later. One command installs everything, including LeRobot and PyTorch (about 6 GB in an empty environment on Linux). No compiler is needed:

    pip install git+https://github.com/sofffik/mlcodec-robotics

Get a public dataset (86 MB), compress it, and train ACT on the result, here for 100 steps:

    hf download lerobot/svla_so101_pickplace --repo-type dataset --local-dir my_dataset
    python -m mlcodec_robotics pack my_dataset packed
    python -m mlcodec_robotics train --dataset.root=packed --dataset.repo_id=me/my_dataset --policy.type=act --policy.push_to_hub=false --steps=100

`train` is LeRobot's own training script with the same options. For SmolVLA, compute the picture features once before training (NVIDIA GPU):

    python -m mlcodec_robotics features packed --policy lerobot/smolvla_base
    python -m mlcodec_robotics train --dataset.root=packed --dataset.repo_id=me/my_dataset --policy.path=lerobot/smolvla_base --policy.push_to_hub=false --steps=100 --rename_map='{"observation.images.up": "observation.images.camera1", "observation.images.side": "observation.images.camera2"}'

`--rename_map` gives the cameras of this dataset the names that `smolvla_base` expects. For long runs `keys` makes the step faster still: [guide](docs/guide.md#6-how-do-i-make-smolvla-training-faster).

A first look without any dataset:

    git clone https://github.com/sofffik/mlcodec-robotics && cd mlcodec-robotics
    python examples/01_numbers.py

simulates a robot arm and prints

    raw 2,187,456 bytes -> 100,889 bytes (4.6 %)
    one window: {'observation.state': (16, 6), 'action': (16, 6)}
    every value came back bit for bit

## When to use it, and when not

Use it when

- you fine-tune **SmolVLA** with its vision and language model frozen, which is LeRobot's default, and without random image augmentation;
- you store **many recordings of numbers**: telemetry, logs of a fleet, datasets without video;
- your dataset keeps its **pictures as PNG**, or depth and video **without loss**;
- you want to know which **episodes look damaged** before you train.

Do not expect much when

- your dataset is **mp4 video**, as most LeRobot sets are: the video is lossy already and stays the same file, so the whole set hardly shrinks (0.4 % on svla_so101_pickplace);
- you hope that **faster loading** speeds up training: with two workers a T4 waited for data half a percent of the time, with or without this package;
- you train **another policy** than SmolVLA: it reads packed folders, but its steps take as long as before;
- you need **decoding on the GPU**: use [nvCOMP](https://developer.nvidia.com/nvcomp), which is far faster and larger.

## How it works

```mermaid
flowchart LR
    D[LeRobot dataset] -->|pack| P[packed folder]
    P -->|numbers| N["numbers.mrob: one model for all episodes"]
    P -->|pictures| W["pictures.mrof: lossless WebP or 16-bit depth"]
    P -->|video| V["mp4 unchanged, lossless video recoded"]
    P -->|features| F["output of the frozen vision model"]
    N & W & V & F -->|train| L[LeRobot training]
    P -->|unpack| D2[the same dataset again]
```

**Training.** In SmolVLA the picture and text tokens never look at the robot state or at the actions, and in the default recipe nothing that
belongs to them is trained. So the vision model gives the same output for a frame in every epoch. `features` stores that output, 123 KB for a frame
and camera, and training reads it instead of decoding video and running the model. The rest of the frozen part runs without gradients,
and empty places after the text are left out. Storing the output of a frozen model is a known technique; the package's part is the integration into LeRobot, which compares itself with LeRobot's own pass at the first step.

`keys` goes one step further: it also stores the keys and values of the frozen language model, rounded to 2 bits a number on average. The layers repeat each other, so all of them are first turned together to their principal axes, a step known from [KVTC](https://arxiv.org/abs/2511.01815). This is the only thing in the package that is not exact, and it is off unless you run the command.

**Numbers.** One small statistical model is learned for the whole dataset: how each sensor is quantised, how it follows from its own past and
from other channels, such as a joint from its command. The model is stored once, and every episode is coded on its own against it. Therefore short
episodes compress as well as one long recording, and any window can be read without the rest.

More: [what we found, and how](docs/findings.md), [architecture](docs/architecture.md), [theory](docs/theory.md), [what did not work](docs/what-did-not-work.md).

## Use cases

| Use | Status |
|---|---|
| Fine-tuning SmolVLA on your own demonstrations | Verified for speed, memory and loss; not on a real robot |
| Archives of joint, force and IMU recordings | Verified on 35 public sets |
| Datasets with PNG pictures | Verified on 20 cameras |
| Finding damaged episodes | Verified on artificial damage: finds some kinds, misses others |
| GR00T, pi0 and other policies with a frozen backbone | Not supported yet |

The full table with evidence: [docs/use-cases.md](docs/use-cases.md).

## Limitations

- The SmolVLA step times above come from one dataset and single runs. At batch 8 the step is only 1.5 times faster, at batch 32 about 4.5 (features) and 5 times (keys). How well the trained policy works was tested
  in one simulator only, on ten tasks and with two trainings each, which cannot rule out a loss of a few points; not on a real robot.
- Features take much more disk than the video they come from: 2.9 GB for a dataset of 86 MB. They fit one vision model and one picture size. Keys take 4.4 GB, are rounded, and fit one policy, one text for each task and one order of the cameras.
- Reading all numbers is 1.1 to 2.7 times slower than reading Parquet, from files that are 2.7 to 10 times smaller.
- Reading some columns without the last stored one skips the checksum; call `Reader.verify()` first when that matters.
- Tested on Linux and Windows, x86-64. ARM and macOS are not tested.
- Checksums find accidental damage, not manipulation: do not open files from sources that you do not trust.

All limits of the formats: [docs/reference.md](docs/reference.md#limits).

## Documentation

- [Guide](docs/guide.md): from a dataset to a trained policy, with troubleshooting
- [Reference](docs/reference.md): Python functions, commands, file formats
- [Questions and answers](docs/faq.md)
- [Examples](examples/README.md), [benchmarks](benchmarks/README.md), [predictions made before the runs](docs/PREDICTIONS.md)
- For coding agents: [AGENTS.md](AGENTS.md)

Related projects: [mlcodec](https://github.com/sofffik/mlcodec) (model weights and checkpoints),
[mlcodec-replay](https://github.com/sofffik/mlcodec-replay) (roll back a training run), [ffmpeg-dcx](https://github.com/sofffik/ffmpeg-dcx) (lossless video), [all projects](https://github.com/sofffik).

## Citation, licence, contact

Cite with [CITATION.cff](CITATION.cff). Free for noncommercial use under [PolyForm Noncommercial 1.0.0](LICENSE.md); companies may
evaluate it free for 60 days, see [COMMERCIAL.md](COMMERCIAL.md). For a licence or a question, open an [issue](https://github.com/sofffik/mlcodec-robotics/issues). Built with AI coding agents under my direction. Design, research questions and validation are mine. [Sofia Budman](https://github.com/sofffik)
