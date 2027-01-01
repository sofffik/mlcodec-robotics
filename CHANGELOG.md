# Changelog

The versions follow [semantic versioning](https://semver.org). File formats are not frozen before 1.0.

## 0.1.1 - 2026-12-30

### Fixed

- A library built with Zig, as always on Windows, used every instruction of the processor that built it and could stop with an illegal instruction on
  another computer.
- The video decoder did not load when built with GCC 10 or older.

### Added

- Prepared for PyPI.

### Changed
- float32 readings in a changed unit are recognised in float64 columns that also hold missing values, very small readings or a few of another origin; before, one such reading was enough to miss them. Four streams of GrandTour take less than half the space (`results/units_hidden.txt`), most datasets do not change. The file format is the same: version 0.1.0 reads the new files.

### Documentation
- SmolVLA policies trained with stored features and stored keys were tested in the LIBERO-Object simulator: not worse than LeRobot's own by more than 10 points ([benchmarks](benchmarks/README.md#success-in-the-simulator)).

## 0.1.0 - 2026-12-24

First public version.

### Added
- Faster SmolVLA training: the frozen part runs without gradients, its picture features can be stored (`features`, `train`).
- Paths that a simulator repeats exactly from episode to episode are stored once (such files, and those of the next two points, start with `MROBOT04`; all others stay `MROBOT03`).
- float32 readings that were changed to another unit in float64 are recognised; the constant is found from the data.
- The columns are coded in the order that predicts best and read in the order of the dataset.
- Empty places after the text cost nothing in SmolVLA training, and the faster pass compares itself with LeRobot's own at the first step.
- `keys`: SmolVLA's frozen language model stored in 2 bits a number, for a still faster step at the price of disk space and of a small rounding.
- `pack` and `unpack` for whole LeRobot datasets; LeRobot trains on the packed folder.
- `check`: episodes that look damaged, also by a sensor that was cut off.
- `.mrob` files with one model for all episodes, `Reader.window` and the vector decoder behind `Reader.load`.
- Pictures as lossless WebP or video, lossless video and 16-bit depth with built-in coders.
- One `pip install` brings everything, also without a C compiler.

### Fixed
- Datasets that store the state before the action, as most LeRobot sets do, gave larger files than the published sizes: up to 9 % on ALOHA, 51 % on cmu_stretch, 4.6 times on PushT.
- The commands did not start on Python 3.10 and 3.11.
- `features` failed on Windows at its last step, because a finished file was still open.
