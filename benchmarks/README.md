# Benchmarks

What was measured, on what, and how to repeat it. Every table comes from a file in [results](../results); the forecasts written before the runs are in
[docs/PREDICTIONS.md](../docs/PREDICTIONS.md).

- **Exactness is part of every size:** each script decodes its result and compares it bit for bit before it prints a number.
- **Rivals** run at the strongest settings we know, each under the same condition: every episode can be read alone, and all shared parts are counted.
- **Speeds** are taken in turn on one machine, best or median of several runs as stated. Cloud machines are shared, and single runs differ by up to 1.7 times.
- **GPU training times** are from one run each unless stated.

| Table | Script | Raw results |
|---|---|---|
| [SmolVLA training](#smolvla-training) | `train_smolvla.sh`, `step_smolvla/variants.py` | `results/smolvla` |
| [Success in the simulator](#success-in-the-simulator) | `libero` | `results/libero` |
| [Size of the numbers](#size-of-the-numbers) | `bench_shared.py`, `tables.py` | `results/shared`, `results/rival_sizes` |
| [Against GPU codecs](#against-gpu-codecs) | `bench_gpu.py` (mlcodec) | `results/gpu` |
| [Speed of reading](#speed-of-reading) | `bench_load.py`, `bench_lerobot.py`, `train_twice.sh` | `results/speed_load.txt`, `results/lerobot` |
| [Pictures](#pictures) | `bench_frames.py`, `bench_pictures.py` | `results/frames` |
| [Damaged episodes](#damaged-episodes) | `bench_faults.py` | `results/check` |

The scripts of the numeric rivals are in `benchmarks/robotics` of https://github.com/sofffik/mlcodec, branch robotics-data. `bench_frames.py`, `bench_pictures.py` and `bench_depth.py` compare with
the coders of [ffmpeg-dcx](https://github.com/sofffik/ffmpeg-dcx) and need its Python package (folder `python`; the package `dcx` on PyPI is somebody else's).

## SmolVLA training

LeRobot 0.7.1, its own training script, `lerobot/smolvla_base` with the default recipe, dataset lerobot/svla_so101_pickplace (11,939 frames, 2 cameras, mp4), batch 64, 200 steps, the
same seed; NVIDIA L4, Xeon 2.2 GHz with 12 logical CPUs, 23 December 2026 (`results/smolvla/training_l4.txt`). One run of each way; mean of the reports at steps 100, 150 and 200:

| Way | Seconds a step | Faster | GPU memory | Loss at 50 / 100 / 150 / 200 |
|---|---:|---:|---:|---|
| LeRobot (`train --plain`) | 1.91 | 1.0x | 14.4 GB | 0.410 / 0.257 / 0.217 / 0.209 |
| frozen part without gradients (`train`) | 1.32 | 1.4x | 6.2 GB | 0.410 / 0.257 / 0.217 / 0.209 |
| stored features (`features`, then `train`) | 0.35 | 5.5x | 5.4 GB | 0.410 / 0.257 / 0.217 / 0.209 |
| stored keys (`keys`, then `train`), second run | 0.23 | 8.3x | 5.9 GB | 0.410 / 0.257 / 0.217 / 0.209 |

The time that training waited for data was 0.05 s a step or less in all of them, not counting the start of the program. The keys were measured a day later on the same kind of machine (`results/smolvla/keys_l4.txt`), without LeRobot's own way but with features, which took 0.34 s there. Preparation, once: 220 s and 2.93 GB of disk for the features, 109 s more and 4.4 GB for the keys; the dataset has 86 MB. The
features paid off after about 141 steps, the keys against the features only after about 965. With 1 bit instead of 2 the step took 0.23 s as well. The first version of `keys`, with 8 and 4 bits and no rotation, took 0.25 and 0.23 s and 16.9 and 9.0 GB (`training_l4.txt`). An earlier version took 0.52 s with features, in a run of 60 steps (`training_l4_first.txt`).

One step alone on one real batch of the same dataset, times faster than LeRobot; optimizer and gradient clipping included (`step_smolvla/variants.py`, `results/smolvla/step_l4_variants.txt`, `step_t4_variants.txt`). "Exact keys" are the
keys and values of that batch kept in the memory of the card, a bound for what storing them can give. LeRobot's own means were tried too: bfloat16 autocast and the fused AdamW:

| Card, batch | LeRobot | with autocast | autocast and fused AdamW | no gradients | with features | exact keys |
|---|---:|---:|---:|---:|---:|---:|
| L4, 64 | 1,920 ms | 0.93 | 0.94 | 1.43 | 5.5 | 9.3 |
| L4, 8 | 271 ms | 0.95 | 0.98 | 0.96 | 1.5 | 1.8 |
| T4, 32 | 8,526 ms | 0.89 | not run | 1.11 | 7.7 | 15.8 (with fused AdamW and `torch.compile`) |

With three cameras and batch 32 only an earlier prototype was timed: 5.3 times faster with features on an L4 (`step_and_training_l4.txt`).

The T4 has no bfloat16 of its own, so its large gain says more about the T4 than about this package. The keys are rounded: the policy is trained on rounded keys but later runs on its own exact ones, and equal losses do not test that. The next section does.

To repeat: `bash benchmarks/train_smolvla.sh PACKED STEPS BATCH WORKERS [CAMERA1 CAMERA2]` after `pack`, `features` and `keys`; the error of the gradient: `python benchmarks/step_smolvla/keys_error.py PACKED KEYS_FOLDER...`.

## Success in the simulator

SmolVLA from `lerobot/smolvla_base`, trained for 10,000 steps at batch 32 on the ten LIBERO-Object tasks (454 episodes, 66,984 frames, 2 cameras), then LeRobot's own evaluation: 50 episodes of each task, the same 500 starting scenes for every policy. NVIDIA L4, 30 December 2026 to
1 January 2027 (`results/libero`). Rule and forecast were written before the first run ([PREDICTIONS](../docs/PREDICTIONS.md)); commands: [libero](libero).

| Training | Success, seed 7 / 8 | Mean | Difference, 95 % interval | Verdict | Seconds a step | GPU memory | Training with start |
|---|---:|---:|---:|---|---:|---:|---:|
| LeRobot (`train --plain`) | 92.2 / 88.8 % | 90.5 % | | | 0.92 / 0.97 | 7.7 GB | 157 / 165 min |
| stored features | 92.4 / 91.0 % | 91.7 % | +1.2 (-6.6 to +9.0) | not worse by more than 10 points | 0.20 / 0.21 | 3.3 GB | 48 / 50 min, on a shared card |
| stored keys, 2 bits | 94.0 / 90.0 % | 92.0 % | +1.5 (-6.3 to +9.3) | not worse by more than 10 points | 0.20 / 0.19 | 3.7 GB | 36 / 36 min |

**What it does not show.** That a faster way is better: both differences are within chance. Or that it is not worse by more than 5 points: for that two trainings of each way are too few, since two trainings of the same way already differ by 1.4 to 4.0 points. One simulator, one
set of tasks, no real robot. On the hardest task (number 3) LeRobot's policies succeeded in 46 of 100 episodes, those with features in 56, with keys in 67; on tasks 2 and 5 those with keys were lower, 91 against 97 and 80 against 82.

The printed losses of the three ways differ by 0.001 at most in all 20 reports of each seed. During most of the training with features the card also ran an evaluation, so its time is too long; its seconds a step are from the last 1,500 steps, when the card was free. Preparation, once: 1,127 and 1,178 s and
16.5 GB of disk for the features, 462 and 468 s more and 23.8 GB for the keys; the dataset has 0.59 GB (the log counts disk space in units of 2^20 bytes). With it, a first training with keys took about 63 minutes instead of 161, 2.5 times faster, and every further one on the same data 4.4 times.

## Size of the numbers

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../docs/images/sizes-dark.svg">
  <img src="../docs/images/sizes-light.svg" width="880" alt="Dot chart of 12 datasets in percent of the raw size. This package is smallest on all of them, from 4 percent on aloha_coffee to 50 percent on droid. The table below has the same numbers.">
</picture>

Bytes, every block (episode) readable alone, all shared parts counted. "Best rival" is the smallest of pcodec with one shared
model, pcodec, OpenZL (default, level 9, trained), ALP, fpzip, Blosc2, zstd 19 plain and with a trained dictionary, and Parquet
with dictionary or byte-split encoding.

Counted are the coded blocks and the shared model of the sensor and command columns (for reassemble also forces, for grandtour the IMU, for robomimic_can states and objects), not the frame of a file and the other columns. A finished
`.mrob` file with action and state is larger: 33,224 bytes instead of 31,611 for pusht (5 %), 45,619 instead of 44,992 for so101 (1.4 %). Of g1_humanoid the first 178,454 of 335,446 rows were used, up to a limit of 40 MB; the same
limit applies to grandtour. "As shipped" is Parquet with Snappy, but Zarr with Blosc-LZ4 for grandtour and uncompressed HDF5 for robomimic_can.

Versions and settings: pcodec 1.1.0 at level 12 (8 also tried), zstd through zstandard 0.26.0 at level 19, fpzip 1.2.5, Blosc2 with shuffle or bit shuffle and zstd at level 9, ALP (cwida/ALP, main branch), OpenZL (release branch) at its default, at level 9 and
trained on the very files it then codes, with its trained compressor not charged. The versions of Blosc2, ALP and OpenZL were not recorded in the results; they were the current ones on 21 and 22 December 2026.

| Dataset | Raw | As shipped | This package | Best rival, each block alone | Rival | Difference |
|---|---:|---:|---:|---:|---|---:|
| pusht | 410,400 | 382,347 | 31,611 | 160,666 | pcodec, shared model | -80.3 % |
| so101 | 573,072 | 283,315 | 44,992 | 118,296 | pcodec, shared model | -62.0 % |
| so100 | 942,288 | 341,458 | 66,230 | 96,749 | pcodec, shared model | -31.5 % |
| aloha_coffee | 6,160,000 | 1,984,999 | 247,988 | 490,208 | pcodec, shared model | -49.4 % |
| transfer_cube | 2,240,000 | 2,116,265 | 595,193 | 747,287 | pcodec, shared model | -20.4 % |
| bridge | 2,161,620 | 2,550,406 | 772,470 | 1,333,888 | ALP | -42.1 % |
| berkeley_ur5 | 5,876,340 | 4,223,027 | 1,767,538 | 2,171,899 | pcodec, shared model | -18.6 % |
| droid | 20,566,016 | 20,528,609 | 10,175,960 | 10,976,725 | pcodec, shared model | -7.3 % |
| g1_humanoid | 39,973,696 | 37,981,527 | 18,010,201 | 18,116,398 | pcodec, shared model | -0.6 % |
| reassemble | 33,845,232 | 35,639,140 | 15,697,937 | 17,788,545 | OpenZL level 9 | -11.8 % |
| grandtour | 39,996,672 | 17,114,437 | 4,993,962 | 7,761,551 | pcodec, shared model | -35.7 % |
| robomimic_can | 20,979,128 | 20,979,128 | 9,488,012 | 9,988,704 | zstd 19 + dictionary | -5.0 % |

**Repeated paths.** In robomimic_can objects that the robot has not touched yet move along the same path in every episode, bit for bit. The package stores such paths once; without that the
set takes 10,758,844 bytes, 8 % more than zstd. The step was built on this set, then run on four others of the same simulator (`results/repeats`), against pcodec and zstd with a dictionary only:

| Dataset | Raw | This package | without repeats | zstd 19 + dictionary | pcodec, shared model |
|---|---:|---:|---:|---:|---:|
| lift | 5,412,960 | 2,244,375 | 2,289,497 | 2,936,669 | 3,509,252 |
| square | 20,987,184 | 8,347,913 | 8,638,784 | 10,640,901 | 12,384,948 |
| tool_hang | 39,523,120 | 17,074,186 | 17,074,186 | 22,426,003 | 21,533,443 |
| transport | 39,596,832 | 18,865,100 | 18,865,100 | 22,787,050 | 24,629,679 |

It helps on two of the four; below 1 % it is not used, and on the other sets of the table above it changes nothing.

**Changed units.** The velocities of the ANYmal robot in GrandTour are revolutions a minute in float32, multiplied by 2π/60 in float64. The package finds the constant and codes the float32 numbers; before that the set took 7,246,529 bytes.
OpenZL on the whole recording, where no part can be read alone, takes 5,745,577 bytes, 15 % more than this package with every block readable.

**Hardly any gain.** On the G1 humanoid there is no real gain over pcodec: 0.6 %.

### Against an earlier prototype

An earlier prototype by the same author, made with ChatGPT, on 29 sets of its own list, its smaller mode, its smallest format that reads episodes alone (V3). It is tuned to ALOHA
arms and wins on seven of the nine ALOHA sets; two of its ideas were taken over and made general. Both get the columns of a dataset in its own order, state first; this package then chooses the order to code them in.

| Dataset | Prototype (V3) | This package | Difference | pcodec, shared model |
|---|---:|---:|---:|---:|
| piper-collect | 1,280,407 | 609,602 | -52.4 % | 2,132,069 |
| cmu_stretch | 272,645 | 141,502 | -48.1 % | 193,863 |
| berkeley_autolab_ur5 | 3,211,825 | 1,767,538 | -45.0 % | 2,171,899 |
| jaco_play | 1,855,715 | 1,229,113 | -33.8 % | 1,456,809 |
| asu_table_top | 688,542 | 457,013 | -33.6 % | 573,447 |
| ucsd_pick_and_place_dataset | 2,071,885 | 1,542,506 | -25.6 % | 1,544,487 |
| berkeley_fanuc_manipulation | 1,112,764 | 848,631 | -23.7 % | 927,513 |
| utokyo_xarm_pick_and_place | 230,032 | 181,762 | -21.0 % | 200,200 |
| cmu_franka_exploration_dataset | 53,576 | 42,519 | -20.6 % | 49,243 |
| dlr_edan_shared_control | 356,790 | 307,747 | -13.7 % | 325,540 |
| imperialcollege_sawyer_wrist_cam | 160,647 | 138,900 | -13.5 % | 147,570 |
| dlr_sara_pour | 489,331 | 424,954 | -13.2 % | 457,377 |
| utokyo_pr2_opening_fridge | 421,620 | 371,182 | -12.0 % | 391,504 |
| droid_100 | 1,090,048 | 964,318 | -11.5 % | 1,027,883 |
| koch_pick_place_1_lego | 144,830 | 128,699 | -11.1 % | 175,619 |
| svla_so101_pickplace | 50,107 | 44,992 | -10.2 % | 118,296 |
| svla_so100_pickplace | 71,518 | 66,230 | -7.4 % | 96,749 |
| utokyo_saytap | 2,421,771 | 2,245,814 | -7.3 % | 2,339,984 |
| widowx_ai_orange_block_transfer | 143,852 | 135,063 | -6.1 % | 385,806 |
| aloha_sim_transfer_cube_scripted | 660,156 | 625,041 | -5.3 % | 948,213 |
| pusht | 32,121 | 31,611 | -1.6 % | 160,666 |
| aloha_mobile_cabinet | 779,951 | 773,651 | -0.8 % | 1,975,793 |
| aloha_sim_insertion_human | 735,733 | 737,259 | +0.2 % | 940,262 |
| aloha_static_candy | 171,431 | 175,159 | +2.2 % | 380,123 |
| aloha_mobile_wipe_wine | 287,848 | 297,807 | +3.5 % | 727,857 |
| aloha_static_towel | 145,835 | 150,934 | +3.5 % | 305,537 |
| aloha_static_coffee | 237,832 | 247,988 | +4.3 % | 490,208 |
| aloha_static_battery | 133,227 | 139,033 | +4.4 % | 284,175 |
| aloha_sim_transfer_cube_human | 566,874 | 595,193 | +5.0 % | 747,287 |

## Against GPU codecs

nvCOMP 6.1.0 on a Tesla T4: Cascaded, Bitcomp, ANS, Zstd, GDeflate (default and level 5) and LZ4, each on the plain bytes and on byte planes (`split+`). Every episode can be
read alone, in both. The column shows the smallest of the 14 results, checked bit for bit (`results/gpu/nvcomp_t4.json`; script `bench_gpu.py` in the mlcodec repository). The sizes of this package are those of the table above, `results/shared`:

| Dataset | Raw bytes | this package | nvCOMP | mode | difference |
|---|---:|---:|---:|---|---:|
| pusht | 410,400 | 31,611 | 241,010 | split+Zstd | -87 % |
| so101 | 573,072 | 44,992 | 242,045 | Zstd | -81 % |
| aloha_coffee | 6,160,000 | 247,988 | 1,598,791 | Zstd | -84 % |
| transfer_cube | 2,240,000 | 595,193 | 1,160,540 | split+GDeflate 5 | -49 % |
| so100 | 942,288 | 66,230 | 305,452 | split+Zstd | -78 % |
| droid | 20,566,016 | 10,175,960 | 13,105,134 | split+Zstd | -22 % |
| bridge | 2,161,620 | 772,470 | 1,734,506 | split+Zstd | -55 % |
| berkeley_ur5 | 5,876,340 | 1,767,538 | 3,419,962 | split+Zstd | -48 % |
| g1_humanoid | 39,973,696 | 18,010,201 | 23,050,784 | split+GDeflate 5 | -22 % |
| reassemble | 33,845,232 | 15,697,937 | 22,013,148 | split+GDeflate 5 | -29 % |
| grandtour | 39,996,672 | 4,993,962 | 9,347,610 | split+Zstd | -47 % |
| robomimic_can | 20,979,128 | 9,488,012 | 12,322,352 | split+Zstd | -23 % |

**nvCOMP decodes far faster.** Whole recordings of the larger sets decode at up to 45 GB/s in its fastest mode and 1.5 to 8 GB/s in its smallest one, on the card; this package reads whole sets at
130 to 400 MB/s on 8 logical CPUs (see [Speed](#speed-of-reading)). nvCOMP has no model that is shared by the episodes, which is where most of the difference in size comes from.

## Speed of reading

Reading a whole set, MB of raw numbers per second, in turn on one Colab machine (Xeon 2.2 GHz, AVX2, 8 logical CPUs; `benchmarks/bench_load.py`,
`results/speed_load.txt`). "Episode by episode" is a loop over `Reader.episode`, the only way there was before `Reader.load`:

| Dataset | episode by episode | `load`, 1 thread | `load`, all | Parquet, 1 thread | Parquet, all |
|---|---:|---:|---:|---:|---:|
| pusht | 29 | 145 | 234 | 233 | 259 |
| svla_so101_pickplace | 45 | 100 | 127 | 224 | 338 |
| aloha_static_coffee | 56 | 111 | 330 | 374 | 846 |
| droid_100 | 54 | 102 | 213 | 388 | 575 |
| berkeley_autolab_ur5 | 30 | 127 | 396 | 409 | 832 |

`load` is 3 to 13 times faster than the loop: eight episodes are decoded side by side in the elements of a vector (all blocks share one model, so
they take the same path), and threads share the episodes. The file format did not change. Parquet still reads 1.1 to 2.7 times faster, from files that are
2.7 to 10 times larger. A processor without AVX2 uses threads only. A single short window still decodes one block at a time, at the old speed.

Samples per second from a DataLoader with 2 workers, LeRobot 0.7.1 on the dataset and on the packed folder, medians of 5 runs in turn
(`benchmarks/bench_lerobot.py`, `results/lerobot`):

| Dataset, samples of | LeRobot | packed | |
|---|---:|---:|---:|
| svla_so101_pickplace (mp4), ACT | 42.8 | 41.1 | 0.96x |
| the same, Diffusion Policy | 22.5 | 24.4 | 1.08x |
| pusht_image (pictures), ACT | 465 | 890 | 1.9x |
| the same, Diffusion Policy | 276 | 490 | 1.8x (an earlier run, raw output not kept: 1.18x) |

The machine is shared and single runs differ by up to 1.7 times. Memory of the loader with 2 workers: 146 -> 110 MB (pusht_image), 95 -> 81 MB (svla_so101_pickplace).

**Faster loading does not make training faster.** LeRobot's training script on a Tesla T4 with 2 CPU cores and 2 workers, 120 steps, each run twice in turn (`benchmarks/train_twice.sh`,
`results/lerobot/training_on_t4.txt`), seconds per step after the first 20:

| | waiting for data | computing, original | computing, packed |
|---|---:|---:|---:|
| ACT, svla_so101_pickplace, batch 8 | 0.002 to 0.003 | 0.48 to 0.53 | 0.51 to 0.53 |
| Diffusion Policy, pusht_image, batch 64 | 0.003 | 0.67 to 0.68 | 0.67 to 0.68 |

Waiting is about half a percent of a step, with or without this package, because two workers prepare samples about three times faster than the T4 uses them. The losses are the same.
arXiv 2611.40047 measured 1.0 to 3.5 % for ACT and SmolVLA on 32 CPU cores. A much faster GPU next to few CPU cores was not measured.

## Pictures

Percent of the pictures as shipped, first two episodes, at most 100 frames and 30 million pixels of each. `ep`: one group of
frames per episode; `10`, `1`: a keyframe every 10 frames, every frame. `dcxv2`, `dcxv3`: bitstream versions; 3 decodes several
times faster. x264 and x265 are lossless RGB (veryslow, medium), webp is lossless, ffv1 codes each frame alone.

| Dataset, camera | Size | PNG as shipped | webp | ffv1 | x264 | x265 | dcx | dcxv2 ep | dcxv3 ep | dcxv3 10 | dcxv3 1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SWEEP-Bench, exterior_image_1_left | 224x224x3 PNG | 12,738,633 | 73.3 % | 77.8 % | 18.1 % | 21.4 % | - | 19.5 % | 22.2 % | 30.5 % | 85.5 % |
| SWEEP-Bench, wrist_image_left | 224x224x3 PNG | 9,836,497 | 70.9 % | 72.8 % | 63.4 % | 68.5 % | - | 59.5 % | 63.6 % | 67.1 % | 82.7 % |
| aloha_mobile_shrimp_image, cam_high | 480x640x3 PNG | 17,196,077 | 63.0 % | 54.0 % | 48.8 % | 65.0 % | - | 26.9 % | 25.4 % | 30.7 % | 55.8 % |
| aloha_mobile_shrimp_image, cam_left_wrist | 480x640x3 PNG | 8,050,345 | 57.9 % | 54.1 % | 57.3 % | 86.5 % | - | 34.8 % | 28.6 % | 33.3 % | 53.9 % |
| aloha_mobile_shrimp_image, cam_right_wrist | 480x640x3 PNG | 12,130,276 | 64.3 % | 59.4 % | 67.8 % | 99.4 % | - | 38.1 % | 37.0 % | 41.1 % | 62.0 % |
| aloha_sim_insertion_human_image, top | 480x640x3 PNG | 5,049,302 | 48.3 % | 69.9 % | 79.4 % | 94.5 % | - | 46.7 % | 32.5 % | 37.3 % | 54.1 % |
| digit3a_hardware_box_pickup_dataset_rgbd, rgb | 240x424x3 PNG | 28,368,557 | 71.5 % | 69.9 % | 27.3 % | 28.4 % | - | 19.3 % | 18.6 % | 24.8 % | 71.5 % |
| digit3a_hardware_box_pickup_dataset_rgbd, depth | 240x424 PNG | 10,980,414 | - | 79.9 % | - | - | 86.2 % | - | - | - | - |
| kitchen, image | 1080x1920x3 PNG | 31,362,844 | 56.4 % | 49.6 % | 81.0 % | 90.8 % | - | 47.2 % | 49.0 % | 49.1 % | 50.3 % |
| lerobot_derek_depth, global_depth | 480x640 PNG | 25,549,591 | - | 70.1 % | - | - | 80.7 % | - | - | - | - |
| libero, image | 256x256x3 PNG | 13,197,845 | 61.0 % | 58.3 % | 26.5 % | 27.9 % | - | 15.1 % | 15.9 % | 22.3 % | - |
| libero, wrist_image | 256x256x3 PNG | 12,260,501 | 63.5 % | 59.1 % | 92.0 % | 96.7 % | - | 51.6 % | 55.5 % | 58.4 % | - |
| libero_spatial_lerobot_mask_depth, image | 256x256x3 PNG | 11,221,380 | 66.0 % | 61.1 % | 21.3 % | 24.0 % | - | 13.8 % | 14.6 % | 21.5 % | 69.7 % |
| libero_spatial_lerobot_mask_depth, wrist_image | 256x256x3 PNG | 11,468,535 | 63.5 % | 62.5 % | 71.5 % | 74.6 % | - | 52.9 % | 57.4 % | 61.2 % | 71.0 % |
| libero_spatial_lerobot_mask_depth, image_mask | 256x256x3 PNG | 453,810 | 40.9 % | 95.5 % | 18.7 % | 24.1 % | - | 52.4 % | 36.7 % | 42.4 % | 82.7 % |
| metaworld_mt50, image | 480x480x3 PNG | 40,820,980 | 60.1 % | 61.5 % | 14.8 % | 16.7 % | - | 13.9 % | 13.3 % | 18.7 % | 61.6 % |
| outdoor-depth, depth | 720x1280 TIFF | 58,986,304 | - | 12.3 % | - | - | 13.7 % | - | - | - | - |
| paris_street, image | 720x1280x3 PNG | 39,892,223 | 54.9 % | 47.6 % | 78.9 % | 96.7 % | - | 45.9 % | 47.8 % | 47.9 % | 48.0 % |
| pusht_image, image | 96x96x3 PNG | 229,847 | 41.4 % | 106.7 % | 21.3 % | 27.7 % | - | 44.4 % | 70.4 % | 79.3 % | - |
| roboeval_lerobot_dataset, rgb_head | 256x256x3 PNG | 3,824,391 | 67.5 % | 72.2 % | 54.6 % | 64.8 % | - | 35.7 % | 41.4 % | 47.6 % | 82.8 % |
| roboeval_lerobot_dataset, rgb_left_wrist | 256x256x3 PNG | 4,728,206 | 67.7 % | 74.2 % | 77.0 % | 89.9 % | - | 60.5 % | 67.1 % | 70.8 % | 77.7 % |
| roboeval_lerobot_dataset, rgb_right_wrist | 256x256x3 PNG | 4,742,293 | 68.9 % | 79.3 % | 63.2 % | 74.4 % | - | 59.0 % | 64.3 % | 67.8 % | 76.9 % |
| xarm_lift_medium_image, image | 84x84x3 PNG | 184,502 | 52.9 % | 54.7 % | 82.4 % | 93.5 % | - | 32.5 % | 47.7 % | 54.8 % | - |

- By default every picture is coded alone as WebP (method 4), because training reads rows in random order. A single picture is not what DCXV was made for:
  with a keyframe every 10 frames it read PushT about 5 times slower than LeRobot reads the PNG files (raw output not kept), with WebP the same loader is 1.2 to 1.9 times faster than LeRobot.
- For storage, `frames --gop 10` codes the pictures as a video with DCXV. With a camera that stands still this is far smaller (digit3a: 25 % of the PNG against 72 %).
- An episode of a camera that would not get smaller stays as it is.
- On very small synthetic frames (PushT, 96 pixels) x264 is much better than DCXV.
- The rows with `dcx` are 16-bit depth coded as float32 with the older coder DCX, on which FFV1 was smaller. The package now codes 16-bit depth with another coder, DCX16 (`results/depth40`).
- Most LeRobot sets keep mp4 video and gain nothing here: of 413 public sets looked at, 46 keep pictures (noted in docs/PREDICTIONS.md; the list was not kept).
- With `gop=10` a random read decodes 5.5 frames on average for one wanted.

## Damaged episodes

Two episodes of a public set are damaged on purpose, everything is trained again on the damaged set, and the findings are read; five repeats, so 10 damaged
episodes for every number; differences of 2 or 3 are chance. None of these sets was used to build the finder, except for the last kind of damage (`benchmarks/bench_faults.py`, `results/check/faults_with_cut.txt`):

| Damage | aloha_static_pro_pencil | aloha_mobile_chair | berkeley_mvp |
|---|---:|---:|---:|
| commands 8 rows off | 10 | 10 | 6 |
| noise on one sensor | 9 | 10 | 8 |
| 8 rows lost | 7 | 5 | 5 |
| one sensor frozen for a quarter of the episode | 5 | 8 | 2 |
| one sensor updates every third row | 4 | 7 | 0 |
| two sensors swapped | 7 | 1 | 2 |
| largest values cut off | 3 | 9 | 0 |
| untouched episodes named | 2 of 25 | 4 of 55 | 8 of 80 |

The sign for cut-off sensors was improved on these three sets, so its numbers there are not a test. On three sets kept aside it found 4 (aloha_mobile_shrimp), 5 (aloha_static_ziploc_slide) and 7 of 10 (svla_so100_stacking) and named no untouched episode.

It works best for robots that are led by a second arm, and it misses a good part of the damage even there. On earlier sets without such an arm (nyu_franka_play) simple rules were
better. On 34 published sets, with earlier and looser rules, some of the findings were read by hand: one episode in which the robot never moves and one probable gap were real, many others were false.
It also reports angles that leap by a full turn, as in nyu_franka_play: harmful for training and easily missed.

The same damage, one so101 set (used for tuning, so the best case for this package), done to the finished dataset and, in brackets, before its statistics were written: trajlens 0.4.0 finds lost rows in 4 of 4 (3 of 3) and nothing else; it also calls
the untouched set "unsafe to train on", because it compares the average of all joints with the mean of the first. lerobot-quality-gates 0.1.7 finds nothing. This package:
commands off 4 of 4 (3 of 3), noise 4 (3), swapped 4 (3), frozen 3 (2), sticky 3 (1), lost rows 2 to 3 (1), cut off 0 (0) - measured before the sign for cut-off sensors existed.

**For a full audit use [Calibra](https://github.com/Calibra-Robotics/Calibra) or [RoboAudit](https://github.com/parkjb0826/roboaudit).** They check much more (cameras, timestamps, duplicates,
labels) and are more mature; they were read, not run. What is added here is small: noise, found with the compression model, and time shifts between commands and sensors, found with a simple rule.

## How much of a dataset this can save

Packing a set with mp4 video saves almost nothing (0.4 % on svla_so101_pickplace): the video has lost its detail already, and in 53 much-downloaded
LeRobot sets with video the numbers are 1.8 % of the bytes in the median, 0.6 to 7 % for the middle half (`benchmarks/share_of_numbers.py`; 39 of 100 could not be read). Most sets are like this. Sets with pictures: 60 % smaller (pusht_image, 31.6 -> 12.7 MB). It pays where there is no video (telemetry, logs of a fleet), where frames are kept without loss, and over
slow links.
