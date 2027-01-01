# Theory

## Why the frozen part of SmolVLA can be computed once

A SmolVLA input is a prefix of picture and text tokens, one state token, and noisy action tokens. Two properties of the default recipe matter:

1. **The attention mask is one-way.** State and action tokens attend to the prefix; prefix tokens attend only to each other. The activations of the prefix are therefore a function of
   pictures and text alone, not of the state, the actions, the noise or the time step of flow matching.
2. **No trained parameter lies in the prefix.** With `freeze_vision_encoder` and `train_expert_only`, both on by default, only the projections of state and action and the action expert are trained.

From (1) and (2), with trained parameters θ, frozen parameters φ, prefix p and the rest r, the loss is L = f(θ; h(φ; p), r), and dL/dθ needs the values of h but no derivative of h. So:

- running the prefix without gradients changes neither the loss nor dL/dθ, except for rounding;
- a picture's share of the prefix input, v = vision(φ; picture), is a constant of the training run and can be stored, as long as the picture is not changed at random.

These statements follow from the mask and the recipe. They were also checked numerically: with equal weights and noise, in bfloat16 the loss agrees within
0.03 % and the gradient norm within 0.7 % in three settings (`results/smolvla/step_and_training_l4.txt`), and 60 steps of training print equal losses.

**Break-even.** With preparation time P, a step of s seconds before and s' after, the features pay off after P / (s - s') steps. On an L4: 220 / (1.912 - 0.348) = 141 steps.

**One step further: keys and values.** The keys and values of the frozen language model are constant too, for one pair of pictures and one text. With them ready, one step was 9.3 times faster on an L4 instead of 5.5,
and 15.8 instead of 7.7 on a T4 (single steps from memory, without reading from disk). They take 2.83 MB for a frame with two cameras and a short text: 16 layers x keys and values x 138 tokens x 320 numbers x 2 bytes.
Measured on real frames of svla_so101 (`results/smolvla/kv_compressed.txt`):

| Kept as | MB a frame | Gradient of a batch off by, two batches of 8 |
|---|---:|---:|
| bfloat16 | 2.83 | 0.2 and 0.3 % |
| exactly, by general coders (zstd on split bytes, first run) | 2.0 | as above |
| 8 bits for each number | 1.41 | 0.4 and 0.7 % |
| 4 bits, the text in 8 | 0.76 | 3.7 and 3.1 % |
| 3 bits, the text in 8 | 0.59 | 7.7 and 9.2 % |

Exact coding gains little because the low bits are noise. Rounding works because the cameras stand still: the mean of every place in the picture, taken off first, makes the error at the same step of half a standard
deviation 13.5 % -> 3.3 % on the first batch.

**What `keys` stores.** The 16 layers repeat each other. So all 10,240 keys and values of a place are turned together to their principal axes, found on 512 frames, and every axis of every place gets its own whole number of bits, 0 to 8, always one more where it takes away most
of the error. Rotation and bits for every axis are transform coding, known for keys and values from KVTC (arXiv 2511.01815); there an entropy coder follows. Here none does: every frame has the same size, any frame can be read alone, and the card decodes it with shifts and one matrix product.
Compared on 16 frames that the axes had not seen, only the pictures rounded, on a CPU (`results/smolvla/keys_forms_cpu.txt`):

| Pictures kept as | MB a frame | Gradient off by, svla_so101 | LIBERO |
|---|---:|---:|---:|
| 4 bits, no rotation (the first version of `keys`) | 0.66 | 5.1 and 2.8 % | 1.7 and 1.3 % |
| 1.5 bits, every layer turned alone | 0.25 | 4.6 and 6.0 % | 3.0 and 2.6 % |
| 2 bits, all layers together (`keys`) | 0.33 | 0.9 and 0.5 % | 0.3 and 0.2 % |
| 1 bit, all layers together | 0.16 | 1.4 and 1.5 % | 0.8 and 0.6 % |

The command itself, pictures and text rounded, on an L4 in bfloat16, four batches of 32 of svla_so101 against LeRobot's own step (`results/smolvla/keys_l4.txt`; some of these frames may be among the 512):

| Kept as | MB a frame | Tables, once | Gradient off by | Decoding 64 frames |
|---|---:|---:|---:|---:|
| nothing stored, the exact faster pass | | | 0.5 to 0.7 % | |
| 1 bit | 0.18 | 156 MB | 1.0 to 2.2 % | 27 ms |
| 2 bits (the default) | 0.35 | 207 MB | 0.7 to 1.1 % | 28 ms |
| 3 bits | 0.53 | 259 MB | 0.6 to 1.0 % | 41 ms |

## How the numbers are coded

Let x[c, t] be channel c in row t of an episode.

**Prediction.** p[c, t] = b + Σ w · x[c', t - l], a sum over a few terms: the channel's own past at lags 1 to 3, and earlier channels at lags 0 to 31. The terms and weights are chosen in training from: last value,
straight line, least absolute error on the own past, and fits on other channels at the delay where they agree best (a joint follows its command some rows later).

**Whole numbers.** Sensors are quantised, so x is mapped to a whole number n without loss, in the way that suits the channel: the index in the table of its distinct values; n of x = ref + n · step, where
the step is found from the data; or the bits of the float as an ordered integer. The residual is z = n(x) - n(p).

**Changed units.** A reading that was a float32 number and was then multiplied by a constant in double precision fills all 64 bits, and half of them look like noise. The drives of the ANYmal robot
in GrandTour report revolutions a minute; the recording holds radians a second, exactly float32(x) · 2π/60. The constant is not looked up: a float32 number is an integer below 2^24 times a power of two, so the
ratio of two readings is a ratio of two such integers, and a continued fraction finds them from the double. All other readings then narrow the constant down to one double, up to its sign and a power of two, which the float32 number takes over; every value is checked bit for bit. The power is chosen so that the smallest reading stays inside the range of float32.
Missing values (NaN) and infinities fit every constant and are passed over in the search. A few readings of another origin, up to one in ten, such as a gap filled with a number or values rounded in another way, would hide the constant: they are kept as they are in the table of the
repeated paths (next paragraph), and a neighbour takes their place in the coded channel. To find the constant then, small samples of the channel are tried until one holds no such reading. Used only where the file shrinks by 1 % or more.

**Repeated paths.** A simulator that starts from the same state computes the same numbers. Stretches of six rows or more that come back bit for bit in a later episode are kept once in the shared part, and an episode
names the pieces it takes from there. Used only where the file shrinks by 1 % or more.

**Order of the columns.** A channel can be predicted from channels coded before it, not after it. A robot follows its commands, so commands should come first, but many datasets store the state first. The gain of every
column from every other is estimated by least squares, the best order is tried against the given one, and the smaller file is kept. The reader returns the columns in the order of the dataset.

**Entropy coding.** Small z are symbols of their own; larger ones are a bucket plus raw bits; values that the model has never seen are escaped and stored whole. The symbols are coded with
rANS ([Duda](https://arxiv.org/abs/1311.2540)) and 12-bit frequencies. The table is chosen by a context: how large the last residuals of this channel and of the channel before were, or how fast the channel is expected to move.

**Recomputed signals.** Where a simulator computed a value in double precision from recorded inputs and stored it in single, the prediction may run on its own unrounded results. If the fitted recurrence is
exact, all residuals are zero: PushT shrank from 83,866 to 31,813 bytes with this step (noted in PREDICTIONS.md on the day; the older coder was not kept).

**Assumption.** The model is learned from the dataset that it codes, so it is optimal for nothing else. New episodes can be coded with an old model, at the cost of escapes for new values.

## Finding damaged episodes

The price in bits of an episode under a model of the other episodes measures how unusual it is. `check` compares this price with what the movement of the episode explains, and adds simple rules for frozen sensors, leaps,
missing rows and shifts in time. The idea that odd records compress badly is old; no claim of novelty is made.

## References

- SmolVLA: [arXiv 2506.01844](https://arxiv.org/abs/2506.01844). Storing the output of a frozen encoder is a standard technique, also for robot training; what this package adds is a checked integration into LeRobot. [arXiv 2611.40047](https://arxiv.org/abs/2611.40047) stores
  ResNet-18 features for ACT (1.32 to 1.45 times faster), [VLA-ZO](https://arxiv.org/abs/2610.06271) keeps the keys and values of pi0.5's frozen model on disk while it adapts the model without gradients,
  [arXiv 2610.21389](https://arxiv.org/abs/2610.21389) keeps those of a frozen vision-language model for faster inference.
- Steps of quantised floats: [pcodec](https://github.com/pcodec/pcodec), [ALP](https://github.com/cwida/ALP), `mlcodec.rules`. Sensor series: Sprintz, Chiasson (2020).
- Robot data: VIREL (arXiv 2607.22433), Robo-DM (arXiv 2505.15558).
