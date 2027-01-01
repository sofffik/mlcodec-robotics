# What did not work

Kept because each of these looks like a good idea.

| Idea | Result | Decision |
|---|---|---|
| Faster loading makes training faster | A T4 waits for data 0.5 % of a step with two workers; packed and original folders train equally fast | Look for time inside the step instead |
| Running the frozen part of SmolVLA without gradients is enough | 1.2 times faster at batch 64, but slower at batch 8: 10 % in the first version, 4 % in the current one (one step on an L4) | Kept for its memory (14.4 to 6.2 GB); the speed comes from stored features |
| Store keys and values of the frozen language model exactly | 2.83 MB a frame, and general lossless coders save only 30 %, because the low bits are noise | Solved by rounding: 0.35 MB, the loss of 200 steps equal to three digits |
| Turn the keys and values of every layer to their own principal axes | At 1.5 bits a number the gradient was off by 2.6 to 6.0 %, no better than plain rounding to 4 bits; the layers repeat each other, and that is where the gain is | All 16 layers are turned together: 0.3 to 1.1 % at the same size (`results/smolvla/keys_forms_cpu.txt`) |
| Code pictures with the video codec DCXV | With a keyframe every 10 frames it read PushT about 5 times slower than LeRobot reads PNG (raw output not kept) | WebP by default; DCXV on request (`--gop`), for storage |
| Recode mp4 without loss | The exact pixels of a lossy video take many times more than the file | mp4 stays as it is |
| Compress simulator data by prediction alone | On robomimic_can zstd with a dictionary was 8 % smaller: it copies paths that the simulator repeats exactly | Solved: such paths are stored once, now 5 % smaller than zstd |
| Beat pcodec on the G1 humanoid | Practically no gain: 0.6 % | Stated in the tables |
| Code the columns in the order of the dataset | The state came before the action, and the whole PushT file took 180,007 bytes instead of 66,681; the published sizes had been measured the other way round | Solved: the order is chosen from the data |
| Find cut-off sensors by one measure alone, or tuned on two sets | On other sets up to 5 more untouched episodes named, 0 to 3 of 10 found | Two of three measures have to agree, after the lag between joint and command is taken out: 4 to 7 of 10 on three sets kept aside, still 0 of 10 on berkeley_mvp |
| Store the outputs of GR00T N1.7's frozen backbone | Not built. LeRobot crops its pictures at random in training, so one stored output per frame does not fit | Only SmolVLA is supported |
| The same for pi0 and pi0.5 | Not built. By default nothing in them is frozen | It could fit their mode that trains only the action expert, but [a study on LIBERO](https://arxiv.org/abs/2611.09964) found that this mode costs them 23 to 56 points of success, so it is not planned |

The forecasts made before the runs, with those that were wrong: [PREDICTIONS.md](PREDICTIONS.md).
