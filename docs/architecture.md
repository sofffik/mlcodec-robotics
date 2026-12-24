# Architecture

## Components

```mermaid
flowchart TB
    CLI["__main__.py: commands"] --> DS["dataset.py: pack, unpack, manifest"]
    CLI --> FZ["frozen.py: SmolVLA features and faster step"]
    CLI --> QU["quality.py: check"]
    DS --> LR["lerobot.py: Parquet to columns and back"]
    DS --> FR["frames.py: pictures"]
    DS --> VI["video.py: lossless video"]
    LR --> CO["container.py: .mrob file"]
    CO --> CD["codec.py: model and training"]
    CD --> C1["csrc/rbt.c, rbt_many.h"]
    CD --> MC["_mlcodec: csrc/mlcodec"]
    FR & VI --> DX["_dcx: csrc/dcx"]
    ST["storage.py: reader for LeRobot"] --> CO & FR & VI & FZ
    TD["torch_data.py: windows without LeRobot"] --> CO & FR
    QU --> CD
```

| File | Job |
|---|---|
| `codec.py`, `csrc/rbt.c` | Learn the model of a dataset; code and decode one block |
| `csrc/rbt_many.h` | Decode eight blocks side by side with AVX2 or AVX-512 |
| `container.py` | The `.mrob` file: header, model, index, blocks, checksums; `Reader` |
| `units.py`, `repeats.py`, `orders.py` | Three things found in the numbers before coding: a changed unit, paths that repeat exactly, the best order of the columns |
| `lerobot.py` | Reads the Parquet files of a dataset and writes them again |
| `frames.py`, `video.py` | Pictures (`.mrof`) and videos that hold their pixels exactly (`.mrov`) |
| `_dcx`, `csrc/dcx` | Built-in copy of the video and 16-bit depth coders of [ffmpeg-dcx](https://github.com/sofffik/ffmpeg-dcx) |
| `_mlcodec`, `csrc/mlcodec` | Built-in copy of a part of [mlcodec](https://github.com/sofffik/mlcodec): codes the model (value tables and integers) |
| `dataset.py` | Looks at every file of a dataset, picks a coder, checks the result |
| `storage.py` | Registers the packed format with LeRobot's `DatasetReader` |
| `frozen.py` | Runs SmolVLA's frozen part without gradients and stores picture features |
| `keys.py` | Stores the keys and values of SmolVLA's frozen language model in 2 bits a number (the only part that rounds) |
| `rotate.py` | Turns the numbers of all layers to their principal axes and gives every axis and place its own whole number of bits; used by `keys.py` |
| `quality.py` | Compares the episodes of a dataset with each other |

## Data flow of `pack`

1. Every file is listed. Links to folders, and names that could not be unpacked on every system, are refused.
2. Parquet files under `data/` are split: numeric columns, pictures, and the rest (text, lists of changing length).
3. A video is probed: 8 frames are coded without loss and compared with what the file spends on a frame. Only a file that would shrink is coded,
   written, restored and compared; otherwise it is copied.
4. Everything is read back. A SHA-256 of every file goes into `mrob/manifest.json`.
5. The folder takes its final name only at the end, so a run that was cut off leaves no folder that looks complete.

## Design decisions

**One model for the dataset, episodes coded alone.** A model in every episode costs more than it saves in short ones; one stream for all episodes cannot be read from
the middle. A shared model gives both. On aloha_coffee it takes 14,950 of 247,993 bytes.

**Predictions in IEEE double, in a fixed order, without fused multiply-add.** Decoding repeats the arithmetic of coding, so one different rounding would destroy the data. The build sets
`-ffp-contract=off`, and the library tests itself when it is loaded.

**Training reads the packed folder; it does not unpack it.** `storage.py` takes LeRobot's own reader and replaces only where rows and frames come from. LeRobot still computes windows, padding and
transforms, so every policy sees the same samples.

**Features are stored as they are, uncompressed.** Training reads them in random order through a memory map. Compression would cost processor time in every step for files that can be computed again.

**Pictures as lossless WebP, each alone.** Training reads rows at random. Coding pictures as a video is smaller with a camera that stands still but has to decode
several frames for one.

## Rejected alternatives

[What did not work](what-did-not-work.md) lists them with their measurements.
