# Shared-model episodes: predictions (2026-12-22, before the first run)

Question: how close can independently readable episodes come to the size of one whole recording?
Rivals with a shared part: pcodec "wrapped" (one chunk header per channel, one page per episode), zstd with a trained dictionary.

1. pcodec wrapped ends within 3-8 % of pcodec on whole recordings. It, not "pcodec per episode", is the bar.
2. The shared model alone (global value table or step, own-channel prediction, shared frequency tables) brings ALOHA Coffee
   per episode from 814,879 to 330,000-380,000 bytes, below pcodec wrapped.
3. Prediction from other channels at the same moment helps where action and state are the same joint: another 5-15 % on ALOHA,
   SO-100/101, G1; about nothing on PushT and Bridge.
4. DROID, REASSEMBLE and G1 have noisy mantissas: total gain over pcodec wrapped below 8 %.
5. robomimic (simulated float64) keeps losing to zstd-type matching, because actions and states repeat values exactly.
Stop rule: if the estimate is not at least 5 % below pcodec wrapped on most sets, the package uses pcodec wrapped as its coder.

## Against the V3 prototype made with ChatGPT (written 2026-12-22 before the run)

Same arrays, every episode readable alone, all shared parts and indexes counted. The prototype's published sizes were
known for its own sets; this coder had never seen the 23 sets of that list that are not among our 12.
1. The published sizes of the prototype reproduce to the byte.
2. This coder is smaller on at least 12 of the 18 sets that are not ALOHA (shared tables, links between channels).
3. The prototype is smaller on the ALOHA family by 10-20 % (adaptive prediction plus mixing of ten models) and on PushT
   by 60 % (the simulator's controller is recomputed from the commands).
4. On bridge, droid and g1_humanoid, which the prototype never saw, this coder is smaller by 10-40 %.

Result for PushT, same day: 83,866 -> 31,813 bytes with the carry mode (prototype: 32,121). The idea of recomputing the
state from the commands comes from the prototype (and from `mlcodec.replay`); there the controller family is written into
the code, here the recurrence is found from the data. Checked separately: with the constants published in gym-pusht
(k_p 100, k_v 20, dt 0.01, 10 steps) 0 of 50,888 coordinates differ; prediction 3 was therefore wrong for PushT.

## Movement context and formula grid (2026-12-22)

Estimated before building (conditional entropy, tables charged): -11 % on so101 and aloha_coffee, -1 % on transfer_cube,
0 on bridge. Real files: so101 50,400 -> 46,054 (-8.6 %), aloha_coffee 279,909 -> 249,117 (-11.0 %). The idea to count
errors in the direction of the expected movement comes from the prototype's ALOHA coder; here it needs no joint numbers
or delays written into the code. Grids are now computed, not kept as tables: before, a grid of more than 2^19 values was
refused, which cost GrandTour 38.8 % against pcodec.

Tables shared by similar channels, same day: so101 46,054 -> 44,992, so100 66,637 -> 65,800; episodes the model has not seen: -14 % and -11 %.

## 2026-12-22, evening: decoding speed, float32 numbers in float64 columns, camera frames

Done before the runs below were started.

- Decoder: four channels side by side, equal frequency tables kept once. Laptop, synthetic arm, old and new in turn: 48 -> 33,
  44 -> 34, 56 -> 47 ns per value (busy machine). Expected on the Colab machine: 1.3-1.8 x. Size: +4 bytes per lane and block.
- GrandTour lost by 34 % because float32 numbers stored as float64 were not recognised in 585 of 691 float64 channels: the
  ordered integer of a negative number ends in ones, not zeros. Such columns are now coded as float32. Expected: from +34 % to
  between -5 % and +5 % against pcodec.
- robomimic: zstd with a dictionary (9,988,704) beats this package (11,295,373). About 28 channels are resting objects whose
  full-precision values repeat exactly from episode to episode; nothing here copies such repeats. Not fixed.

Camera frames. Most LeRobot sets keep lossy video (AV1, H.264, H.265): recoding it without loss makes it larger, so it must stay
as it is. Of 413 public sets whose info.json was read, 46 keep frames as pictures. Sets for the test were chosen before any
result by origin and small files (benchmarks/bench_frames.py). Expected for DCXV on RGB (G, B-G, R-G modulo 256 as 4:4:4):

- against the PNG as shipped: -40 to -80 % on simulator frames, -25 to -45 % on real cameras;
- against x264 lossless RGB veryslow: within 10 % either way; against FFV1: 10-40 % smaller;
- small frames (84-96 pixels) may lose, since the codec was tuned at 1080p.
- depth as 16-bit pictures: no expectation; the codec holds 10 bits, so depth needs its float32 sibling (DCX) or a split.

## 2026-12-22, night: raw depth of cameras (a measurement only; DCX is not used by the package)

Sets, fixed now, all depth as uint16, licence as given on Hugging Face: DerekLX/lerobot_derek_depth (Apache-2.0),
se3labs/real-robodojo-teleop-500 (CC-BY-4.0, FFV1 gray16), kelvinzhaozg/digit3a_hardware_box_pickup_dataset_rgbd (Apache-2.0).
Not blind for the third: DCX 86.2 % and FFV1 79.9 % of its PNG are already known. The first two have not been looked at.

- uint16 -> float32 -> DCX -> uint16 is exact for all 65,536 values (float32 holds integers up to 2^24).
- Size, smallest first: JPEG XL, FFV1, DCX (5-12 % larger than FFV1), PNG16, zstd 19, RVL. DCX is made for smooth float
  depth of renderers; sensor depth has holes and coarse steps.
- Speed on one core: RVL decodes above 300 MB/s and is the fastest; DCX 20-60 MB/s; JPEG XL encodes slowest.
- What would change the decision: DCX goes into the package only if it is the smallest on at least two of three sets.

### 2026-12-22, after digit3a: why DCX lost, and a coder made for 16-bit depth (written before any test of it)

digit3a: DCX 23.25 % of raw, FFV1 21.54, JPEG XL (effort 7) 16.77. Reading the source gives three causes. Expected effect of removing each:

1. DCX codes the bits of a float32. One millimetre is 2^13 there, so about 13 zero bits per pixel are coded at about 0.02 bit each.
   The same coder on the integers themselves: 21-22 % (level with FFV1).
2. Pixels without depth (0) spoil the prediction of their neighbours. A separate map of the holes: 1-2 points less.
3. One predictor per frame, coarse contexts. Several predictors weighted by their recent errors, mixed contexts: 2-4 points less.

Goal: smaller than JPEG XL effort 7 and at least as fast to decode (15.7 MB/s on the same machine).
Tuning uses digit3a and lerobot/outdoor-depth ONLY. derek and robodojo are held out, plus one set chosen later; they are coded once, at the end.

### 2026-12-22: the depth coder (research/depth16/d16.c) on sets it has not seen, written before the run

Tuned on digit3a and outdoor only; there 15.0 % and 5.6 % of raw against 15.4 % and 6.6 % for JPEG XL effort 7. Corrected causes: the float bits cost
4.4 points on digit3a (I expected 1.5); in digit3a two thirds of the frames repeat the frame before; pixels beside holes are quarters of the depth.
Held out: derek, robodojo (two cameras), g1 (RealSense D435, raw and aligned), realsense (wrist, moving), oak (720p). 40 frames per clip, not 100, to finish in time.
Expected: DCX on integers beats DCX as published on every camera; d16 is smaller than FFV1 on every camera and than JPEG XL effort 7 on at least
5 of 7; warm start gives another 1-6 %; d16 decodes at 8-15 MB/s, slower than JPEG XL effort 7 on most cameras.

## Damaged episodes on five sets the method has not seen (written before the run, 2026-12-22)

Sets: aloha_static_battery, koch_pick_place_1_lego, aloha_mobile_cabinet, droid_100, ucsd_pick_and_place_dataset. Tuned on so101 and so100.
Expected share of damaged episodes ranked first: noisy and sticky 90 % or more, shifted 80 %, swapped 80 %, frozen 70 %, dropped 55 %,
clipped 40 %; at most 5 % of the untouched episodes reported. If more are reported, look at them by hand: they may be real.

Outcome: right for robots that are led by a second arm (koch, both aloha sets), wrong for droid and ucsd, where most damage except noise and
swapped channels does not stand out, and 48 of 120 untouched ucsd episodes were reported. After this a rule was added: a sign shown by more
than one episode in twenty is a habit of the dataset. Those five sets are therefore no longer unseen; the rule is judged on new ones:
aloha_static_towel, aloha_mobile_wipe_wine, berkeley_autolab_ur5, utokyo_xarm_pick_and_place. Expected: aloha sets as before, the two others weak.

## Published datasets, no artificial damage (written before the second run, 2026-12-22)

First run: 11 published sets of 11 authors. Read by hand: one empty episode (the robot does not move at all) and one jump of command and sensors
in the same row; most `limit` and some `frozen` findings were false, the joint had reached the end of its range. After that the end of the range
was excluded and the sign `idle` added. Second run: sets of other authors. Expected: at most 5 % of all episodes named, at least one episode
that is really broken when read by hand, and fewer than half of the findings false.
Artificial damage with the final rules on sets not used before (aloha_static_tape, aloha_static_vinh_cup): as for the other aloha sets.

Correction (2026-12-22): every share above came from a model trained on undamaged data and then shown the damaged episode. In use the model is
trained on the damaged set and gets used to the damage (sticky on so101: 51 -> 11, 33 -> 5). Those shares are withdrawn. The finder now judges
each half of the episodes with a model of the other half, and the test damages two episodes and trains everything again.

## Final run of the finder (written before the run)

Rules are frozen after the tuning sets so101 and so100. Sets never used for the finder: aloha_static_screw_driver, aloha_sim_insertion_human,
nyu_franka_play_dataset. Expected found: noisy 90 %, shifted 80 % on the aloha sets and near 0 on nyu (no arm that leads), sticky 75 %, swapped 60 %,
frozen 60 %, dropped 30 %, clipped 15 %; at most one untouched episode in fifty named.
Third batch of published sets, new authors: under 3 % of episodes named; at least a third of the findings right when read by hand.

Outcome of the final run: worse than expected. aloha_static_screw_driver / aloha_sim_insertion_human, found of 10: noisy 10 / 4, shifted 10 / 10, frozen 7 / 5,
dropped 6 / 6, swapped 5 / 0, sticky 4 / 4, clipped 0 / 0; 3 of 50 untouched episodes named on both. nyu: dropped 5, frozen 1, shifted 1, swapped 0; there the
simple rules were better. Two causes found: one unusual channel (a gripper) raised the limit for all others; and the alarms on nyu were real: angles
that leap from pi to -pi. Now every channel has its own limit, and such leaps are reported as `turn`. So these three sets are used up too.

## Last run (written before it)

Sets: aloha_static_pro_pencil, aloha_mobile_chair, berkeley_mvp. Expected found of 10 on the aloha sets: noisy 9, shifted 9, frozen 6, dropped 5, swapped 6,
sticky 5, clipped 1; at most 2 of 50 untouched episodes named. berkeley_mvp: about half of that. Whatever comes out is what the README says.

**Outcome** (`results/check/faults_final.txt`), found of 10, pro_pencil / mobile_chair / berkeley_mvp:

| | expected (aloha) | pro_pencil | mobile_chair | berkeley_mvp |
|---|---:|---:|---:|---:|
| noisy | 9 | 9 | 10 | 7 |
| shifted | 9 | 10 | 10 | 7 |
| frozen | 6 | 4 | 8 | 4 |
| dropped | 5 | 7 | 5 | 4 |
| swapped | 6 | 7 | 1 | 1 |
| sticky | 5 | 4 | 7 | 3 |
| clipped | 1 | 0 | 1 | 0 |
| untouched named | 2 of 50 | 2 of 25 | 3 of 55 | 7 of 80 |

Right on the whole for the aloha sets, wrong for `swapped` on mobile_chair and for the number of untouched episodes named (2.5 times more than expected).
Afterwards, from an independent review and not from these numbers: the rule `turn` was made stricter, missing values and very short episodes are set aside, and sensors
come before commands whatever the order in the file. The benchmark already gave them in that order.

## Rivals (2026-12-22)

The first table with trajlens was wrong: it called the untouched set unsafe too, and its changing messages about that were counted as finds. Counted again by the checks that
complain and by how many things (`results/check/trajlens_recount.txt`), it finds lost rows and nothing else.

## Training on a cheap machine (written before the run, 2026-12-22)

One T4 with 2 CPU cores, LeRobot's own training script, 2 workers, original and packed in turn. Expected: ACT with mp4 waits for data (over 20 % of a step) and packing changes
nothing there; Diffusion Policy on pictures waits less than 20 %, packed at most 10 % faster per step.

**Outcome:** wrong for ACT. It waits 0.002 to 0.003 s of a 0.5 s step (0.5 %), not over 20 %. Diffusion Policy waits 0.4 %; packed and original take the same time. The error of the
forecast: it compared loading speed with nothing. A T4 uses 16 samples a second with ACT, two workers deliver 42; with Diffusion Policy it is 95 against 276. Losses are equal at the logged digits at all
printed steps but two (l1 loss 0.788 and 0.789), and the two runs of the original set differ from each other in the same way.

## SmolVLA without repeating the frozen part (written before each run, 2026-12-23)

Expected on an L4, batch 64, two cameras: the frozen tokens without gradients 1.2 to 1.5 times faster, with stored picture features 2 to 3 times faster. Below 1.5 with
features it would not have been worth building.

**Outcome, one step alone** (`results/smolvla`):

| Card, batch, cameras | no gradients | no gradients + stored features |
|---|---:|---:|
| L4, 64, 2 | 1.21 | 3.9 |
| L4, 32, 3 | 1.22 | 4.4 |
| L4, 8, 2 | 0.90 | 1.4 |
| T4, 32, 2 | 1.09 | 7.4 |
| T4, 8, 2 | 1.01 | 6.0 |

The first forecast holds only for large batches; with 8 it is slower. The second was too low: the vision model takes more of the step than expected. The T4 has no bfloat16 of its
own, so its gain says more about the T4 than about this package.

Second run, with PyTorch's attention kernel added: expected 0.43 to 0.46 s a step with features instead of 1.95 s, 4.2 to 4.6 times faster, same losses.

## Repeated paths of a simulator, 23 December 2026

The stage was found and built on robomimic_can alone. Before it was run on other sets of the same simulator (lift, square, tool_hang, transport; proficient human, low-dimensional), the forecast was: smaller than zstd with
a dictionary on at least three of the four, and no change on the eleven other sets of the size table.

Outcome: smaller than zstd with a dictionary on all four, by 17 to 24 %, but not because of this stage: it saves 2.4 % on square and 0.02 % or less on the others, so it is now used only from 1 % on. The eleven other sets did not change by a byte.

## Changed units and the order of the columns, 23 December 2026

No forecast was written before these two: both were found while looking for the reason of a loss. OpenZL took 5.7 MB for the whole GrandTour recording where this package took 7.2 MB; its sizes channel by channel showed that
the velocities held no more than float32 numbers. The order came up by accident, when a control run put the state before the action and PushT became 4.6 times larger. Published sizes had been measured with the
action first, real files were often written the other way round.

## Keys and values of the frozen model, compressed, 23 December 2026

Storing the keys and values of the frozen language model makes a step on a T4 15.8 times faster instead of 7.7, but takes 2.8 MB for each frame. Forecast before the measurement on real frames of svla_so101: exact coding leaves about
75 % of the size; 8 bits about 40 % with entropy coding and a loss that moves by less than 0.1 %; 4 bits 15 to 20 % and less than 0.5 %.

Outcome: exact coding leaves 70 % with zstd on split bytes and an estimated 62 % with the best table for each channel, better than expected but still no help. 8-bit words, without entropy coding, moved the loss by 0.04 to 0.05 % and the
gradient by 0.4 to 0.7 %. 4 bits moved the loss by 0.4 to 1.0 % with everything in 4 bits, more than forecast, and by 0.3 to 0.6 % with the text in 8 bits; the gradient by 3 to 4 %.

On an L4 at batch 64 (no forecast was written for the time): 0.25 s a step with keys in 8 bits and 0.23 s in 4 bits, against 0.35 s with features and 1.91 s in LeRobot. The losses printed at steps 50, 100, 150 and 200 were the same to three digits in all five ways.

## Does the faster training give an equally good policy? 23 December 2026, written before the first run

SmolVLA from `lerobot/smolvla_base`, fine-tuned by LeRobot's own script on the ten LIBERO-Object tasks of `lerobot/libero` (454 episodes, 66,984 frames), batch 32, 10,000 steps, then LeRobot's own evaluation in the simulator:
50 episodes for each of the ten tasks, the same 500 starting scenes for every policy. Four ways of training with the same seed: LeRobot unchanged, stored features, keys in 8 bits, keys in 4 bits. A second seed with stored features shows how much two
equally good trainings differ by chance.

Rule: a way counts as "not worse" if the lower end of the paired 95 % interval of its success rate, against LeRobot unchanged, lies above -10 points. If a way misses that, its row says so and `keys` gets a warning in the guide.

Forecast: features within 5 points of LeRobot; 8 bits within 5 points; 4 bits within 8 points; the second seed differs by up to 6 points. LeRobot itself reaches 50 to 90 %. Below 20 % or above 97 % the test says little, and the number of steps has to change for all ways.

Rule changed on 24 December 2026, still before the first run, after an independent review: one training for each way cannot tell a worse method from an unlucky seed. Now every way is trained with two seeds, and the interval holds both the choice of the scenes and the spread
between seeds, pooled over all ways (`benchmarks/libero/compare.py`). Two margins are reported, 10 and 5 points; every sentence about the result names its margin, and one seed gives no verdict. Tried on 120 made-up tests with a known truth: a way that is 21 points worse
was never called equal. A way that is equal is shown to be "not worse by more than 10" in 82 % of the tests if the luck of a training moves its success by about 1 point, in 28 % if by about 4; "by more than 5" in 23 and 7 %. So "not shown" will not mean "worse".

The words, fixed before the first run: "worse" if the whole 95 % interval lies below 0; "not worse by more than 10 (or 5) points" if its lower end lies above that; both can be true at once and are then both said; "no verdict" in every other case, and whenever a way or LeRobot itself has only one finished seed.
Normal luck of a training is the spread between the two seeds of one way, pooled over all ways; the gap between the two runs of LeRobot unchanged is printed next to the table. A way is stopped early only if its first seed solves less than a third of what LeRobot's usual range promises (below 17 %); it is then reported as failed, not left out.

The ways are LeRobot unchanged, stored features, and stored keys in the form that the package recommends by then. Forms of the keys that are dropped before the run are listed as not run, not as failed.

Outcome, 1 January 2027 (`results/libero`): LeRobot unchanged 92.2 and 88.8 %, features 92.4 and 91.0 %, keys in 2 bits 94.0 and 90.0 %. Against LeRobot features +1.2 points (-6.6 to +9.0), keys +1.5 (-6.3 to +9.3): both "not worse by more than 10 points". A margin of 5 points is not shown for either.
The spread between seeds of one way is 2.2 points, the two runs of LeRobot differ by 3.4. The forecast held: features within 5 points, seeds apart by up to 6 (1.4 to 4.0). LeRobot itself came out at 90.5 %, just above the expected 50 to 90 %, but below the 97 % where the test would say little. No form of 2 bits had a forecast of its own.
Two earlier slots were lost when the laptop slept and one when the cloud machine was taken away; none of them had a finished evaluation. In one of them a policy trained with keys had solved 30 of 30 episodes of one task when the machine was lost; all its trainings were repeated.

## Sensors that were cut off, 23 December 2026, written before the held-out sets were run

`check` found 0, 1 and 0 of 10 episodes with a cut-off sensor. A new sign, `cut`, was chosen on so101 and so100 only, from ten candidates, with 300 cut episodes each: 59 and 71 % found at a strength of 5, with 0 and 1 of 49 untouched episodes above it; the limit was set to 5.5.
Forecast for the three sets that were not used: aloha_static_pro_pencil 6 of 10, aloha_mobile_chair 6, berkeley_mvp 4; at most one more untouched episode in fifty named than before; the other kinds of damage unchanged within 1.

Outcome: wrong on two counts. 3 of 10 on aloha_static_pro_pencil and 0 of 10 on berkeley_mvp (aloha_mobile_chair was stopped before that part), and 5 more untouched episodes named (2 of 25 and 3 of 55). The reason was found on these sets: a small constant offset between a joint and its
command added up over hundreds of rows. Now twice the usual error of the prediction is taken off first, and the limit is 5. These three sets are therefore no longer held out for this sign.

Second forecast, for three sets not looked at with this sign: aloha_static_vinh_cup 4 of 10, aloha_mobile_shrimp 6, koch_pick_place_5_lego 5; no untouched episode named because of `cut` in at least two of the three.

Outcome of the untouched part: wrong again. 4 of 80 episodes of aloha_static_vinh_cup and 2 of 50 of koch_pick_place_5_lego were named because of `cut`; the run was stopped there. A joint follows its command by 3 to 6 rows, which made the prediction worse than it has to be. Now this lag is
taken out first, and two of the three measures (how sharp and long the stops are, how far the partner bulges out, how far the prediction goes past the limit) have to agree. On the seven sets used so far 44 to 92 % are found, 4 % on berkeley_mvp, and 2 of 388 untouched episodes are named.

Third and last forecast, for aloha_mobile_shrimp, aloha_static_ziploc_slide and svla_so100_stacking: 6, 5 and 6 of 10; at most one untouched episode named because of `cut` in all three together. Whatever comes out goes into the table.

Outcome: 4, 5 and 7 of 10, and no untouched episode named because of `cut`; the general rules found 0 on all three, an isolation forest 4, 0 and 0. On the sets seen before: aloha_static_pro_pencil 3 of 10, berkeley_mvp still 0. The price is one more untouched episode named on
aloha_mobile_chair and one on berkeley_mvp. The other kinds of damage moved by up to 3 of 10 there, which `cut` does not cause: the benchmark damages only episodes that were not named before, so one more name changes the random choice. Ten episodes per number cannot show differences of 2 or 3.

## Smaller keys, 23 December 2026, written before the first run

Today 4 bits take 0.76 MB a frame and move the gradient by 3 to 4 %. Rotating the numbers to principal axes and giving every axis a whole number of bits, many of them none, needs no entropy decoder on the graphics card, only a matrix product.
Forecast for a gradient that is off by no more than today's 4 bits: 0.45 MB a frame with one rotation for each layer, 0.35 MB with one rotation over all layers together (neighbouring layers should repeat each other); on LIBERO, where one camera moves with the hand, 20 % more than on svla_so101.
It is built in only if it saves at least a third of today's 4 bits at the same error on both sets.

Outcome: better than forecast with one rotation over all layers, worse with one for each layer. Pictures only, 16 frames not seen before (`results/smolvla/keys_forms_cpu.txt`): over all layers 0.16 MB instead of 0.66 already had a smaller error of the gradient than today's 4 bits on both sets
(1.4 and 1.5 % against 5.1 and 2.8 on svla_so101, 0.8 and 0.6 against 1.7 and 1.3 on LIBERO). One rotation for each layer was no better than today at 0.25 MB. LIBERO did not need more but less. So it was built in, with 2 bits as the default: 0.35 MB a frame with the text.

On the card (24 December, `results/smolvla/keys_l4.txt`; no forecast was written for the time): the gradient off by 0.7 to 1.1 % where the exact faster pass has 0.5 to 0.7 %, 0.23 s a step, 5.9 GB instead of 5.4. 1 bit is as fast and has an error of 1.0 to 2.2 %; 3 bits gain almost nothing.
The simulator test below its own rule is therefore run with 2 bits; the forms with 8, 4, 3 and 1 bits are not run. This was fixed before its first run.
