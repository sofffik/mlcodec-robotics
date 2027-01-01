# Use cases

**Verified**: we ran it on data of that kind; the evidence is linked. **Plausible**: there is a technical reason to expect it to work, but it was not tested.
**Not suitable**: do not use it here.

| Domain | Who needs it | Problem | How to use this | Status | Evidence |
|---|---|---|---|---|---|
| Fine-tuning SmolVLA on demonstrations | Labs and makers with SO-100/101 arms and one GPU | A step repeats a frozen vision model in every epoch | `pack`, `features`, `train` | Verified for speed and memory on two datasets, and for success in one simulator (not worse by more than 10 points); not on a real robot | [SmolVLA training](../benchmarks/README.md#smolvla-training), [simulator](../benchmarks/README.md#success-in-the-simulator) |
| Joint, command and force recordings of arms | Teams that keep thousands of episodes | Parquet is large; general compressors miss the links between channels | `pack`, or `write` and `Reader` for your own arrays | Verified on 34 sets | [Size](../benchmarks/README.md#size-of-the-numbers) |
| Recordings of legged and mobile robots (IMU, odometry) | Field robotics | Long recordings, read in parts | the same | Verified on one set (GrandTour): 36 % smaller than pcodec | [Size](../benchmarks/README.md#size-of-the-numbers) |
| Datasets with PNG pictures | Simulation and lossless camera data | PNG is large and slow to read | `pack` | Verified on 20 cameras | [Pictures](../benchmarks/README.md#pictures) |
| Quality control of demonstrations | Anyone who collects data by teleoperation | Frozen sensors, lost rows, shifted commands spoil training | `check` | Verified on artificial damage; misses a good part, clipping almost always | [Damaged episodes](../benchmarks/README.md#damaged-episodes) |
| Training many policies on one dataset | Sweeps over seeds and hyperparameters | The frozen part is repeated in every run | `features` once, `train` many times | Plausible: features depend on the vision model and the pictures only | [Theory](theory.md) |
| Telemetry of machines that are not robots | Drones, vehicles, industry | Many quantised sensors that depend on each other | `write` and `Reader` | Plausible: the coder knows nothing about robots; not tested | |
| Other policies with a frozen backbone (GR00T, pi0) | Users of larger models | The same repetition | | Plausible, but not built: today only SmolVLA gets faster | |
| Datasets with mp4 video, to save disk | Most LeRobot users | Video is nearly all of the size | Nothing to gain: 0.4 % on svla_so101_pickplace | Not suitable; keep the mp4 or encode it at a lower quality | [Savings](../benchmarks/README.md#how-much-of-a-dataset-this-can-save) |
| Decoding on the GPU | Loaders that feed very fast cards | The processor is the bottleneck | | Not suitable; use [nvCOMP](https://developer.nvidia.com/nvcomp) | [GPU codecs](../benchmarks/README.md#against-gpu-codecs) |
| Full audit of a dataset (cameras, labels, duplicates) | Publishers of datasets | | | Not suitable; use [Calibra](https://github.com/Calibra-Robotics/Calibra) or [RoboAudit](https://github.com/parkjb0826/roboaudit) | |
