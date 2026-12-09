# Ternary weights inside a loop: a trained toy test

**Question.** When one ternary block is applied 8 times, does its rounding error compound once the model is trained, and do two proposed fixes help: free per-pass masks (A) and carrying the rounding remainder of the state (C)? And do a few shared blocks do better than one (section 7)?

**Answer in this toy.**

- The catch is real. On a task that is a pure loop, a 16-bit loop matches 8 separate 16-bit blocks, so looping removes 7/8 of the weights for free. A ternary loop is 2.0 to 2.5 times worse than 8 ternary blocks of the same width, and needs about 5 to 6 times the width to catch up. Looping then cuts the stored weights by 1.4x to 1.5x, not 8x, and the wider block costs 5 to 6 times the compute on every pass.
- Ternary still wins at equal stored bits, inside the loop as well, whenever the budget is below what 16-bit weights need to copy the teacher exactly.
- A (free masks) fails. Error rises 21% to 27% on the distinct teacher and 1.9x to 2.3x on the repeat teacher.
- C (carry) works. It cuts the error 2.3x at 3-bit activations and 1.8x at 4 bits; 4 bits with the carry (0.199) is close to no rounding at all (0.182). At 8 bits it makes no difference.
- Partial sharing (section 7). At equal stored bits, one looped ternary block matches 8 separate blocks only once the layers are more than about half alike, and sharing clearly wins (18% lower error) only on a pure loop. When only neighbouring layers are alike, tie neighbours: 4 blocks as AABBCCDD beat 8 separate blocks by 7%, while the same 4 blocks in rotation are 36% worse. At equal width, one ternary block stays 2.3 to 2.6 times worse than 8 at every level of overlap.

## Setup

- State: 32 numbers at unit length, 8 passes. Teacher block: `h <- normalize(h + tanh(h A) B)`, 32 -> 8 -> 32, full precision.
- Two teachers. **Distinct**: 8 different blocks (65,536 bits at 16 bits per weight). **Repeat**: one block applied 8 times (8,192 bits).
- Students copy the teacher's state after every pass while running on their own state: 3,000 Adam steps, batch 256, fresh random inputs, 3 seeds.
- Students are full precision (trained in 32-bit floats, counted at 16 bits per weight) or ternary (BitNet-style rounding with straight-through gradients, counted at log2 3 = 1.58 bits per weight), as 8 separate blocks or as one looped block. Every looped student also has a per-pass embedding, counted at 4,096 bits.
- Error: RMS distance between the student's and the teacher's state after pass 8, on 4,096 new inputs, mean ± standard deviation over the 3 seeds. Doing nothing scores 0.87 on the distinct teacher and 1.22 on the repeat teacher.

## 1. Same width, pure-loop task: the loop is free at 16 bits and not in ternary

| block width | 16-bit loop | 16-bit, 8 blocks | ternary loop | ternary, 8 blocks | ternary loop / 8 blocks |
|---|---|---|---|---|---|
| 8 | 0.055 ± 0.020 | 0.036 ± 0.002 | 0.618 ± 0.009 | 0.273 ± 0.001 | 2.27x |
| 32 | 0.016 ± 0.001 | 0.022 ± 0.001 | 0.310 ± 0.008 | 0.125 ± 0.003 | 2.48x |
| 128 | 0.014 ± 0.000 | 0.018 ± 0.000 | 0.150 ± 0.001 | 0.076 ± 0.001 | 1.97x |

At width 128 the two ternary layouts start level and only the loop accumulates: from pass 1 to pass 8 the ternary loop goes 0.073 -> 0.150, the 8 ternary blocks 0.069 -> 0.076. A plausible reading: eight different blocks can cancel each other's error, while one block repeats its own.

Ternary loop error against width: 8: 0.618, 20: 0.389, 32: 0.310, 40: 0.278, 81: 0.182, 128: 0.150, 162: 0.132. It falls roughly as width^-0.52, so each halving of the error costs about four times the weights.

Width needed: 8 ternary blocks of width 8 are matched by one looped ternary block of width about 41, and 8 blocks of width 32 by a looped block of width about 180 (extrapolated just beyond the widest loop run). Weights saved by looping: 1.55x and 1.42x, against 8x at 16 bits.

Full precision behaves the same way once the block is too narrow to copy the teacher (width below 8): width 2: loop 0.698, 8 blocks 0.176; width 4: loop 0.430, 8 blocks 0.089.

## 2. Equal stored bits

Distinct teacher (nothing repeats, the worst case for a loop):

| stored bits | 16-bit, 8 blocks | ternary, 8 blocks | 16-bit loop | ternary loop |
|---|---|---|---|---|
| ~16.4k | 0.363 ± 0.001 (width 2) | 0.254 ± 0.000 (width 20) | 0.447 ± 0.002 (width 12) | 0.329 ± 0.000 (width 121) |
| ~32.8k | 0.247 ± 0.001 (width 4) | 0.186 ± 0.001 (width 40) | 0.328 ± 0.002 (width 28) | 0.272 ± 0.004 (width 283) |

For reference, a 16-bit student with 8 blocks of the teacher's own size (65,536 bits) reaches 0.038 ± 0.012, and four times that size 0.014 ± 0.000.

If looping and ternary acted independently, the ternary loop would score 0.313 and 0.247; it scores 0.329 and 0.272, 5% and 10% worse.

Repeat teacher (the best case for a loop):

| stored bits | 16-bit loop | ternary loop |
|---|---|---|
| 6,144 | 0.698 ± 0.003 (width 2) | 0.389 ± 0.001 (width 20) |
| 8,192 | 0.430 ± 0.004 (width 4) | 0.278 ± 0.006 (width 40) |
| 12,288 | 0.055 ± 0.020 (width 8) | 0.182 ± 0.004 (width 81) |

The last row is the teacher's own size, where the 16-bit loop can copy it exactly. Eight ternary blocks reach 0.273 ± 0.001 with 6,492 bits and 0.125 ± 0.003 with 25,968 bits.

## 3. Free masks (A): a seeded sign flip and permutation of the state on each pass

| teacher | student | without masks | with masks | change |
|---|---|---|---|---|
| distinct | 16-bit loop, width 12 | 0.447 ± 0.002 | 0.542 ± 0.002 | 1.21x |
| distinct | 16-bit loop, width 28 | 0.328 ± 0.002 | 0.396 ± 0.004 | 1.21x |
| distinct | ternary loop, width 121 | 0.329 ± 0.000 | 0.418 ± 0.005 | 1.27x |
| distinct | ternary loop, width 283 | 0.272 ± 0.004 | 0.341 ± 0.001 | 1.25x |
| repeat | ternary loop, width 40 | 0.278 ± 0.006 | 0.543 ± 0.015 | 1.95x |
| repeat | ternary loop, width 81 | 0.182 ± 0.004 | 0.424 ± 0.003 | 2.33x |

## 4. Carrying the remainder (C)

Ternary loop of width 81 on the repeat teacher. The block reads the state rounded to b bits. Either the rounded state is what the next pass starts from (write-back), or the full-precision state is kept in a register and only the block's view of it is rounded (carry). Without any rounding the error is 0.182 ± 0.004.

| activation bits | rounded state written back | remainder carried | write-back / carry |
|---|---|---|---|
| 3 | 0.634 ± 0.003 | 0.272 ± 0.002 | 2.33x |
| 4 | 0.363 ± 0.001 | 0.199 ± 0.003 | 1.83x |
| 6 | 0.205 ± 0.002 | 0.185 ± 0.003 | 1.11x |
| 8 | 0.190 ± 0.007 | 0.189 ± 0.005 | 1.01x |

## 5. Rounding after training is not an option

Repeat teacher. Full-precision students rounded to ternary with no retraining, against ternary students trained in place.

| block width | layout | trained at 16 bits | same weights rounded to ternary | ternary trained in place |
|---|---|---|---|---|
| 32 | 8 blocks | 0.022 ± 0.001 | 0.567 ± 0.018 | 0.125 ± 0.003 |
| 32 | loop | 0.016 ± 0.001 | 0.691 ± 0.011 | 0.310 ± 0.008 |
| 128 | 8 blocks | 0.018 ± 0.000 | 0.544 ± 0.006 | 0.076 ± 0.001 |
| 128 | loop | 0.014 ± 0.000 | 0.676 ± 0.022 | 0.150 ± 0.001 |

Rounded after training, the error is 0.54 to 0.69, where doing nothing scores 1.22. Training with ternary weights in place recovers the 8 blocks far better than the loop.

## 6. Checks

- The script was extended after the main runs; two configurations re-run with the final script reproduced their earlier errors to six decimals, and so did a third after the partial-sharing code was added.
- Three times the training steps, same seeds:

| student (distinct teacher, ~16.4k bits) | 3,000 steps | 9,000 steps |
|---|---|---|
| 16-bit 8 blocks, width 2 | 0.363 ± 0.001 | 0.359 ± 0.001 |
| ternary 8 blocks, width 20 | 0.254 ± 0.000 | 0.268 ± 0.005 |
| 16-bit loop, width 12 | 0.447 ± 0.002 | 0.444 ± 0.001 |
| ternary loop, width 121 | 0.329 ± 0.000 | 0.329 ± 0.001 |

  The order of the four is unchanged.
- Largest spread over seeds: 0.020 (repeat teacher, 16-bit loop, width 8).

## 7. Partial sharing: a few blocks instead of one

Teachers between the two extremes. Each of the 8 teacher blocks mixes the repeat teacher's block with its own distinct block, so a set share of each weight's variance is common to all 8 (0% is the distinct teacher, 100% the repeat teacher). Overlap is the mean cosine between the updates two different blocks make to the same state. One more teacher drifts: each block is 0.9 times the previous block plus a fresh part, so neighbouring layers are alike (overlap 0.78) and distant ones much less (overlap 0.19 seven layers apart).

Ternary students, all with the per-pass embedding: K blocks used in rotation (ABAB...), K blocks with neighbours tied (AABB...), or one shared block plus a few private hidden units for each pass. Equal stored bits means 8,192 ternary weights for every layout (17,080 bits with the embedding).

**Equal stored bits** (best in bold):

| shared part of the teacher's weights (overlap) | 1 block, width 128 | 2 blocks ABAB, width 64 | 4 blocks ABCD, width 32 | 8 blocks, width 16 | shared 64 + 8 private per pass | shared 96 + 4 private per pass |
|---|---|---|---|---|---|---|
| 0% (0.00) | 0.320 ± 0.004 | 0.325 ± 0.002 | 0.359 ± 0.011 | **0.271 ± 0.003** | 0.311 ± 0.003 | 0.322 ± 0.005 |
| 50% (0.19) | 0.248 ± 0.001 | 0.262 ± 0.002 | 0.282 ± 0.008 | **0.225 ± 0.007** | 0.244 ± 0.003 | 0.244 ± 0.003 |
| 75% (0.48) | 0.200 ± 0.000 | 0.208 ± 0.003 | 0.228 ± 0.004 | 0.198 ± 0.005 | **0.197 ± 0.002** | 0.202 ± 0.003 |
| 90% (0.76) | 0.175 ± 0.005 | 0.173 ± 0.006 | 0.180 ± 0.002 | 0.181 ± 0.006 | 0.175 ± 0.002 | **0.173 ± 0.002** |
| 100% (1.00) | 0.150 ± 0.001 | **0.144 ± 0.005** | 0.149 ± 0.001 | 0.175 ± 0.006 | 0.173 ± 0.007 | 0.164 ± 0.008 |

- The 8-block stack is best when the layers share nothing or half their weights; one looped block is 18% and 10% worse there.
- At 75% shared, the loop, the stack and both shared cores tie within 3%, while 2 and 4 blocks in rotation are 6% and 16% worse. At 90% all six layouts are within 4% of each other.
- Only the pure loop gives sharing a clear win: 2 blocks in rotation are 18% below the stack, one block 14%. Interpolating, one block matches eight at an overlap of about 0.56.
- The layouts differ in arithmetic per token at equal bits. Relative to the 8-block stack: 4 blocks 2x, 2 blocks 4x, one block 8x, the shared cores 4.5x and 6.25x.

**Same width 32** (the same arithmetic per pass, different stored bits):

| shared part (overlap) | 1 block (7,342 bits) | 2 blocks ABAB (10,588 bits) | 4 blocks ABCD (17,080 bits) | 8 blocks (30,064 bits) | 1 block / 8 | 4 blocks / 8 |
|---|---|---|---|---|---|---|
| 0% (0.00) | 0.474 ± 0.002 | 0.391 ± 0.000 | 0.359 ± 0.011 | 0.204 ± 0.002 | 2.33x | 1.76x |
| 50% (0.19) | 0.401 ± 0.006 | 0.313 ± 0.003 | 0.282 ± 0.008 | 0.161 ± 0.002 | 2.49x | 1.75x |
| 75% (0.48) | 0.343 ± 0.008 | 0.267 ± 0.004 | 0.228 ± 0.004 | 0.130 ± 0.001 | 2.64x | 1.76x |
| 90% (0.76) | 0.326 ± 0.011 | 0.241 ± 0.007 | 0.180 ± 0.002 | 0.124 ± 0.006 | 2.63x | 1.45x |
| 100% (1.00) | 0.310 ± 0.008 | 0.206 ± 0.004 | 0.149 ± 0.001 | 0.129 ± 0.003 | 2.41x | 1.16x |

At the same width, one shared ternary block costs 2.3 to 2.6 times the error of 8 blocks at every level of overlap, the pure loop included, so this cost does not come from the layers being different. Four blocks close most of the gap once the layers are alike (1.45x at 90%, 1.16x at 100%). A stack does not need the pass embedding: 8 blocks of width 32 score 0.204 without it and 0.204 with it on the distinct teacher, 0.125 and 0.129 on the repeat teacher.

**Drifting teacher** (overlap 0.53 over all pairs, 0.78 between neighbours; by distance 1 to 7: 0.78, 0.62, 0.49, 0.39, 0.31, 0.25, 0.19):

| layout (equal stored bits) | error |
|---|---|
| 1 block, width 128 | 0.235 ± 0.003 |
| 2 blocks ABAB, width 64 | 0.237 ± 0.004 |
| 2 blocks AAAABBBB, width 64 | 0.204 ± 0.005 |
| 4 blocks ABCD, width 32 | 0.278 ± 0.003 |
| 4 blocks AABBCCDD, width 32 | **0.191 ± 0.006** |
| 8 blocks, width 16 | 0.205 ± 0.006 |
| shared 64 + 8 private per pass | 0.215 ± 0.001 |

Which passes share a block matters more than how many blocks there are. With neighbours tied, 4 blocks reach 0.191, 7% below 8 separate blocks (0.205; spread over seeds up to 0.006); in rotation the same 4 blocks reach 0.278. At width 32: 1 block 0.387, 2 blocks AAAABBBB 0.274, 4 blocks AABBCCDD 0.191, 8 blocks 0.144.

## Reading

Interpretation of the tables above, not a separate measurement.

- A loop repeats whatever error its block makes. A block that can copy the teacher's step exactly loops for free. A block that cannot (too narrow, or ternary at every width tried) does not, and separate blocks then do much better at the same width.
- The masks take away the one thing a loop relies on, the same features on every pass, so they cost more than the rounding noise they spread out. The earlier simulation compared a masked ternary loop with a masked exact loop, so it saw only the noise.
- The carry fixes rounding of the state and nothing else. It does not touch the weight error in section 1.
- Sharing has two separate effects. At a fixed width, a shared ternary block repeats its own rounding error, a cost that does not shrink as the layers grow alike. At fixed bytes, sharing buys a wider block, which pays only when one block can serve several layers.
- Where similarity is local, which passes share matters more than how many blocks there are: tie neighbours, not alternating layers.

## Limits

- Toy scale: a 32-wide state, 8 passes, tanh blocks and a random teacher. No attention and no language data.
- The teacher is itself a small full-precision network, so 16-bit students at or above its size can copy it exactly. That favours 16 bits there; budgets below the teacher's size are the fair comparison.
- Sections 1 to 6 use the two extreme teachers, no repetition and perfect repetition. Section 7 covers teachers in between, built by mixing weights; how alike the layers of a real trained model are was not measured.
- Every teacher layer is narrow (8 hidden units), so a 16-wide student block can copy one. With wider, more complex layers, thin separate blocks would fall short sooner, and sharing could pay at lower overlap.
- Looped students pay 4,096 bits for the per-pass embedding: a quarter to two thirds of the budgets here, negligible at real scale.
- One training recipe (Adam, peak learning rate 0.01, cosine decay, no weight decay), not tuned per family, and 3 seeds. Tripling the steps moved the four errors in section 6 by -1.1% to +5.6%.
- The looped students' only pass-specific parameters are an additive embedding into tanh units, a weak way to make one block behave differently on each pass. That matters most on the distinct teacher.
- The only full-precision baseline is 16 bits. Rounding to 4 or 8 bits after training, the practical competitor, was not tried.
- Not tested: correction by feedback (B), Hadamard weights (D), and extra passes at the same bytes (more passes than blocks).

## Reproduce

```
pip install jax numpy
python ternary_loop_train.py full       # every number above; about 30 minutes on 2 CPU cores (JAX 0.12.1, Python 3.13)
python ternary_loop_simulation.py       # the earlier numpy-only simulation; about 10 seconds
```

`ternary_loop_results.csv` has one row per configuration with the error after every pass.
