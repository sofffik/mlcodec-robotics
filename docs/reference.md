# Reference

## Python

Everything named here can be imported from `mlcodec_robotics`, except where another module is given. Modules are loaded on first use.

| Function or class | What it does |
|---|---|
| `pack(dataset_dir, out_dir, gop=10)` | Pack a LeRobot dataset into a new folder; returns the manifest (every file, how it was stored and why) |
| `unpack(packed_dir, out_dir)` | Write the dataset again |
| `compress(dataset_dir, out_file, skip_other=False)` | Only the numeric columns, into one `.mrob` file; compare with `verify` afterwards |
| `restore(mrob_file, out_dir, overwrite=False, frames=None)` | The Parquet files again; `frames`: a `.mrof` file whose pictures go back too |
| `verify(dataset_dir, mrob_file)` | Compare every stored value with the dataset; raises `ValueError` at the first difference |
| `write(path, columns, episode_ids, max_block_rows=4096, meta=None)` | Store arrays of your own, without reading them back: `columns` maps names to 1-D or 2-D arrays, `episode_ids` has one integer per row |
| `Reader(path)` | Read a `.mrob` file, see below |
| `compress_frames(dataset_dir, out_file, gop=None)`, `verify_frames(dataset_dir, file)`, `FrameReader(path)` | The same for pictures kept in Parquet |
| `recode(src, dst, gop=10)`, `VideoReader(path)`, `restore_video(src, dst)` | A video that holds its pixels exactly; `recode` returns `None`, or the reason why the video is better left alone |
| `EpisodeWindows(path, window, ...)` | A PyTorch dataset of windows, without LeRobot; `.loader(batch_size, shuffle, ...)` builds whole batches |
| `quality.check(dataset_dir)` | List of `Finding(episode, kind, column, strength, start, text)` |
| `storage` | Import it once and `LeRobotDataset(..., root="packed")` reads packed folders |
| `frozen.speed_up(policy)` | Run the frozen part of a LeRobot SmolVLA policy without gradients; other policies are returned unchanged |
| `frozen.write_features(root, policy, batch_size=32, device=None, num_workers=2, overwrite=False)` | Store the picture features of a packed folder |
| `keys.write_keys(root, policy, bits=2, rename_map=None, batch_size=32, device=None, num_workers=2, overwrite=False)` | Store the rounded keys and values of SmolVLA's frozen language model |

### Reader

| Member | Meaning |
|---|---|
| `episodes`, `columns`, `rows`, `schema`, `meta` | What the file holds |
| `length(ep)` | Rows of an episode |
| `window(ep, start, length, columns=None)` | Those rows as a dict of arrays; `IndexError` outside the episode |
| `episode(ep, columns=None)` | A whole episode |
| `load(columns=None, episodes=None, threads=None, out=None)` | Many episodes, one after another; 3 to 16 times faster than a loop over `episode` |
| `verify()` | Decode everything and check all checksums |

A block has one checksum for all its columns. `columns=[...]` without the last stored column therefore returns data that was **not checked**. When that matters, read all columns or call `verify()` first.

## Commands

`python -m mlcodec_robotics COMMAND --help` lists the options. Errors are one line on stderr with exit code 1.

| Command | |
|---|---|
| `pack DIR OUT [--gop N]` | Dataset to packed folder |
| `unpack DIR OUT` | Packed folder to dataset |
| `check DIR [--json FILE]` | Episodes that look damaged, packed or not |
| `features DIR --policy NAME [--batch-size N] [--device D] [--workers N] [--overwrite]` | Picture features for SmolVLA |
| `keys DIR --policy NAME [--bits N, 0.25 to 6, on average for each number] [--rename_map JSON] [--batch-size N] [--device D] [--workers N] [--overwrite]` | Rounded keys and values for SmolVLA; `train` takes them before the features |
| `train [--plain] ...` | LeRobot's training script; everything else is passed on |
| `compress DIR FILE [--skip-other]`, `restore FILE DIR [--overwrite] [--frames FILE]`, `verify DIR FILE`, `info FILE` | Numbers only |
| `frames DIR FILE [--gop N]`, `verify-frames DIR FILE` | Pictures only |

## File formats

The formats are not frozen before version 1.0: a later version may refuse older files. All numbers are little-endian.

### Packed folder

    data as LeRobot expects it: meta/, videos/ (copied or left out), ...
    mrob/manifest.json      every file with size, SHA-256, how it was stored and why; SHA-256 of the parts below
    mrob/numbers.mrob       numeric columns of data/*.parquet
    mrob/pictures.mrof      pictures of data/*.parquet
    mrob/other.parquet      text and lists of changing length
    mrob/videos/*.mrov      videos coded again without loss
    mrob/features/          features.json and one file of bfloat16 numbers per camera: rows x tokens x width, uncompressed
    mrob/keys/              keys.json, tables.npz (means, principal axes, bits and steps) and keys.bin: one row of rounded keys and values for each frame

`meta/info.json` gets the key `storage_format`, and `meta/stats.json` the quantiles 1, 10, 50, 90 and 99 % where they are missing (pi0.5 needs them). The manifest keeps the original
bytes of both, and `unpack` gives them back.

### .mrob

| Part | Contents |
|---|---|
| 8 bytes | `MROBOT03`, or `MROBOT04` for a file with repeats, channels in a changed unit or columns coded in another order |
| u64, u64, u32 | length of header, length of index, CRC-32 of both |
| header | zlib JSON: columns, episodes and their lengths, rows, length and CRC-32 of the model and of the repeats, order in which the columns are coded, `meta` |
| model | prediction, value tables and frequencies of every channel |
| repeats | only where the header gives their length: stretches of a float channel that come back bit for bit, kept once, and for every block where they belong |
| index | zlib of u32 arrays: rows, bytes and CRC-32 of every block |
| blocks | one per episode, or per 4,096 rows of a long one |

### .mrof and .mrov

`MROFRM02` or `MROVID01`, the coded pictures or packets, a zlib JSON index with a CRC-32 of every packet, its length and CRC-32, and the same eight characters again.

## Limits

- `compress` and `write` store numeric and bool columns, scalar or as lists of fixed length, not float16. `compress` refuses nulls. In `pack` one null in a numeric column leaves all Parquet files uncompressed, as they are.
- Big-endian arrays are accepted by `write` and come back with the same values, little-endian.
- Only plain 8-bit PNG (grey or RGB) and 16-bit grey PNG with nothing but pixels are coded; every other picture is kept byte for byte.
- The PyTorch loader gives 16-bit depth as int32. Pictures with 16 bits per colour can only be had as bytes (`FrameReader.pictures`).
- `compress`, `restore` and `verify` hold all numbers in memory; pictures are held one episode at a time (`restore`: one file).
- Tiny or purely random data does not shrink: 20 rows of 7 random channels take more than raw, because of the model.
- Folders named `.git` and `.cache` are left out of a packed folder and named in the output.
- `check` compares episodes with each other, so a fault of the whole dataset is not seen; it needs at least 8 episodes.
- Features need `resize_imgs_with_padding`, a bfloat16 vision model and pictures without random changes. SmolVLA with `compile_model` is left as LeRobot runs it.
- Tested on Linux and Windows, x86-64. Big-endian processors are not supported.

## Licences of what is installed

The package itself, with the built-in parts of mlcodec: [LICENSE.md](../LICENSE.md). pip brings NumPy, PyArrow, Pillow, PyAV, PyTorch, huggingface-hub and LeRobot under their own licences, all open source; LeRobot and PyTorch pull in more,
among them NVIDIA's proprietary CUDA libraries on Linux and num2words (LGPL). `pip-licenses` lists the complete set of your environment.
