# Questions and answers

### How can I make SmolVLA training in LeRobot faster?
Compute the output of its frozen vision model once and train on that: `python -m mlcodec_robotics features packed --policy lerobot/smolvla_base`, then `python -m mlcodec_robotics train ...`. On an NVIDIA L4
with batch 64 a step fell from 1.91 to 0.35 s, and to 0.23 s with the command `keys`, which also stores the frozen language model, rounded to 2 bits a number. It works with LeRobot's default recipe and without random image augmentation.

### How much GPU memory does SmolVLA fine-tuning need?
With LeRobot 0.7.1, batch 64 and two cameras we measured 14.4 GB; with this package 6.2 GB, 5.4 GB with stored features and 5.9 GB with stored keys. A step at batch 8 took 2.9 GB without the package.

### Does the faster training give the same policy?
The mathematics is the same, the rounding is not. Over 10,000 steps the printed losses differed by 0.001 at most. In the LIBERO-Object simulator the policies succeeded in 90.5 % (LeRobot), 91.7 % (features) and 92.0 % (keys) of 1,000 episodes each, from two trainings a way: not worse by more than 10 points; whether a loss of up to 5 points hides in the noise, two trainings cannot tell. Not tested on a real robot. [Details](../benchmarks/README.md#success-in-the-simulator)

### Can I use it with image augmentation?
The dataset yes, the stored features no: they hold the result for the unchanged picture. Training warns and goes on without them.

### Does it speed up ACT, Diffusion Policy, pi0 or GR00T?
No. These policies can train on packed folders and get identical samples, but their steps take as long as before.

### How do I compress a LeRobot dataset without losing anything?
`python -m mlcodec_robotics pack my_dataset packed`. The command reads its result back and compares every value and pixel. `unpack` restores the dataset.

### Why does my dataset hardly get smaller?
Because it is mostly mp4. That video has lost detail already and cannot be stored exactly in fewer bytes by recoding; it stays the same file. In 53 much-downloaded LeRobot sets the numbers were 1.8 % of the bytes in the median.

### How does it compare with pcodec, zstd and Parquet for robot data?
Smaller on 12 of 12 public sets when every episode must be readable alone: by 0.6 to 80 % against the best rival, 0.6 % on the G1 humanoid and 5 % on robomimic_can. Parquet is 1.1 to 2.7 times faster
to read. Tables: [benchmarks](../benchmarks/README.md#size-of-the-numbers).

### Can I read one window without decoding the whole file?
Yes. `Reader.window(episode, start, length)` decodes only the blocks that hold it, at most 4,096 rows each by default.

### How do I find bad episodes in a robot dataset?
`python -m mlcodec_robotics check my_dataset` compares the episodes with each other. On sets it had never seen it found 6 to 10 of 10 episodes with shifted commands or noise, but only 0 to 7 of 10 with cut-off values.

### Which LeRobot versions and Python versions work?
LeRobot 0.7.1 was tested, with Python 3.12. Datasets of format v2.x and v3 can be packed. Without training, Python 3.10 works too.

### Does it need a GPU?
Only for training at a useful speed. Packing, reading and checking run on the processor, faster with AVX2 or AVX-512.

### What exactly comes back after unpacking?
Copied files byte for byte. Parquet files with the same values, types and row split. Pictures with the same pixels. Lossless videos with the same pixels, times and codec. The file bytes of the last three differ.

### Is it free?
For noncommercial use, yes (PolyForm Noncommercial 1.0.0). A company may evaluate it for 60 days without production use; after that it needs a licence from the author, see [COMMERCIAL.md](../COMMERCIAL.md).
