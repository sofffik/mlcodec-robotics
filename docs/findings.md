# What we found, and how

Three days of work, 22 to 24 December 2026, told in plain words. Every finding has the same four parts: why we looked, how it was found, what it gives, and where it stops.
The formulas are in [theory.md](theory.md), all numbers with their conditions in [benchmarks](../benchmarks/README.md), and the forecasts, wrong ones included, in [PREDICTIONS.md](PREDICTIONS.md).

**The idea.** Recordings of robots are full of rules: a joint follows its command, a movement is smooth, a simulator repeats itself. Find the rules, and only what they do not explain has to be stored. The same question, asked about
training instead of files, is: what does the computer work out again although the answer cannot have changed?

**How we worked.** Write down a forecast, measure, and when the result is worse than a rival's, look for the reason channel by channel. Most findings below began as a lost comparison or a wrong forecast.

## 1. Training is slow because it repeats itself, not because it waits for data

**Why we looked.** The package was built to read data quickly, in the hope that training would become faster.

**How it was found.** The forecast said that training ACT on a small cloud machine would wait for data more than 20 % of the time. Measured on a T4: half a percent. So no way of reading could help, and we looked inside the training step.
There the design of SmolVLA gave the answer. Its large part, which looks at the pictures and reads the task, never sees the state of the robot or the actions, and by default it is not trained. For the same frame it gives the same answer in every epoch, and is computed anew each time.

**What it gives.** `features` computes the answer for the pictures once and stores it. A step on an L4 with batch 64 takes 0.35 s instead of 1.91 s, 5.5 times faster, and training needs 5.4 GB of the card instead of 14.4.
With the same weights and noise, the loss and the gradient were compared with LeRobot's own step: they differ only by rounding.

**Where it stops.** The 5.5 times come from one dataset, one kind of card and runs of 200 steps. At batch 32, on a second dataset and over 10,000 steps, it was about 4.5 times, at batch 8 only 1.5. ACT and Diffusion Policy have no large frozen part, so they do not get faster. Storing the output of a frozen model is a known technique.

## 2. Attention keys can be stored in 2 bits, because the layers repeat each other

**Why we looked.** After the pictures, the largest repeated piece is the language model. The action part does not need its words, only its *attention keys and values*: 10,240 numbers for each of 138 places of the input, which it looks things up in.
Stored, they save the whole language model in every step. But exactly stored they take 2.83 MB a frame, 34 GB for a dataset of 86 MB. Sofia Budman asked whether they could be kept compressed.

**How it was found.** In four steps:

1. *Lossless* compression saved about 30 %. The low bits are noise, and noise does not compress.
2. *Rounding* to 4 bits took about a quarter of the space, but the gradient, the direction in which the model learns, was off by 3 to 4 %. Taking off the mean of every place first helped, because the cameras stand still.
3. *Turning* the numbers of each layer to their principal axes, so that few numbers carry most of the change, helped little.
4. Then the question: do neighbouring layers say the same thing? We turned more and more of them together, at the same size of 1.5 bits a number. The error, as a part of what changes from frame to frame:

| Turned together | svla_so101 | LIBERO |
|---|---:|---:|
| keys or values of one layer | 0.288 | 0.296 |
| keys and values of one layer | 0.246 | 0.254 |
| the same of 4 layers | 0.135 | 0.140 |
| the same of all 16 layers | 0.050 | 0.051 |

Almost six times less error for the same bytes, on two datasets. The forecast had been that 0.35 MB a frame would do as well as the old 4 bits; for the pictures, 0.16 MB already did better.

**What it gives.** `keys` stores 2 bits a number, 0.35 MB a frame. The gradient is off by 0.7 to 1.1 %, where the exact fast step has 0.5 to 0.7 % from rounding alone. A step takes 0.23 s, about 8.3 times faster than LeRobot
(measured on two days, on the same kind of card).

**Where it stops.** This is the only part of the package that rounds. In a [simulator](../benchmarks/README.md#success-in-the-simulator) the policies trained this way succeeded in 92.0 % of the episodes, LeRobot's own in 90.5 %: not worse by more than 10 points. Two trainings each cannot show a smaller margin, and a real robot was not tried. Turning keys to principal axes is known from [KVTC](https://arxiv.org/abs/2511.01815);
[VLA-ZO](https://arxiv.org/abs/2610.06271) keeps the keys of a frozen model on disk while it adapts pi0.5, as far as we saw without compressing them.

## 3. Numbers hide rules, and the rules can be found from the data

Nobody tells the package how a robot works. It tests guesses on the numbers and keeps a rule where it makes the file smaller. Whatever it guesses, every value comes back bit for bit.

**The formula of a simulator (PushT).** *Why:* an earlier prototype was far smaller on this set, because the equation of the simulator was written into its code. *How:* we let the package fit the recurrence itself, from commands to positions, and continue it on its own unrounded results, as the simulator does.
As a check, the constants published for the simulator reproduce all 50,888 coordinates. *Result:* 83,866 -> 31,813 bytes.

**A hidden change of units (GrandTour).** *Why:* the rival OpenZL took 5.7 MB for the recording, we took 7.2. *How:* sizes channel by channel showed that the speeds of the drives, stored in 64 bits, held no more than 32 bits of information. They had been revolutions a minute, multiplied by 2π/60.
The ratio of two readings is then a ratio of two whole numbers, and a continued fraction finds them. *Result:* 7.2 -> 5.0 MB, with every part readable alone.

**Paths that repeat exactly (robomimic).** *Why:* zstd with a dictionary was smaller than this package. *How:* the loss sat in objects that the robot had not touched yet; the simulator moves them along the same path in every episode. *Result:* stored once, the set went from 8 % larger than zstd to 5 % smaller.
On four other sets of the simulator it helped on two, so it is used only where it saves 1 % or more.

**The order of the columns.** *Why:* by accident. A control run had the state before the command, and PushT became several times larger. *How:* a joint can be predicted from its command only if the command is coded first. *Result:* the package now chooses the order; the file of PushT went from 180,007 to 66,681 bytes.

**What it gives.** Together with one shared model for all episodes, the numbers of 12 public datasets take 0.6 to 80 % less than with the best rival.

**Where it stops.** Rules are found where there are any. On the G1 humanoid there is practically no gain, 0.6 %. And most datasets are nearly all video, where the numbers hardly count.

## What comes next

1. **More trainings in the simulator, or a real robot.** The first test passed at the margin of 10 points, by a rule written before the first run ([benchmarks/libero](../benchmarks/libero)). For a margin of 5 points it needs more trainings of each way, for a second set of tasks more data.
2. **GR00T N1.7** is the best candidate for a second model. It is trained with a frozen backbone by default, and in [a study on LIBERO](https://arxiv.org/abs/2611.09964) freezing cost it nothing or almost nothing. In the way stands a random crop of the pictures in every step; storing a few crops of every frame might do, which has not been tried.
   And the gain would be smaller: in [a profile of another team](https://arxiv.org/abs/2611.25460) the vision and text parts take 897 of 1,791 ms of a step, so storing their output could at best make it twice as fast.
3. **Not pi0 and pi0.5.** The same study found that freezing costs them much of their success: 98 % down to 47 % for pi0.5 on the long tasks. A fast way to a worse robot helps nobody.
