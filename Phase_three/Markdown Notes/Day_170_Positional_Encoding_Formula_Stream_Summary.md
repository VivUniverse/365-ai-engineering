# Day 170 | Positional Encoding: The Formula | Stream Summary

**Series:** AI Engineering for 365 Days
**Category:** Phase 3 -> The Transformer Architecture -> Positional Encoding -> Step 6 (the formula), piece 3
**Status at stream end:** Positional Encoding has 5 of 7 steps closed. Step 6 is in progress. Step 7 (the code) has not started.

All examples are hand-invented toy numbers and calculator arithmetic. No outside datasets, images, or paper text were used.

---

## 1. Position-2 check (CLOSED)

Setup: 2 wheels with speeds 1 and 0.01. Wheel 0 at position 2.

| Job | Math | Result |
|---|---|---|
| TURN | 2 x 1 | 2 |
| HEIGHT | sin(2), calculator in RAD | 0.9093 |
| SIDEWAYS | cos(2), calculator in RAD | -0.4161 |

My first attempt gave sin = 0.0348, which came from the calculator being in **DEG** mode. I caught it by comparing against the landmark table: a TURN of 2 sits just past the quarter turn (1.57), where HEIGHT is close to 1.

---

## 2. DEG vs RAD (CLOSED)

The same wheel can be measured with two different rulers.

| Mode | Full turn counts as | What a typed "2" means | sin(2) |
|---|---|---|---|
| DEG | 360 | 2 out of 360, a tiny sliver | 0.0349 |
| RAD | 6.28 (rim distance) | 2 units of rim distance | 0.9093 |

**Rule:** the unit attached to the number picks the mode. How the number was computed does not.

- "90 degrees" means DEG.
- A rim distance such as TURN = POSITION x speed means RAD.
- The positional encoding formula's angles are in radians.
- `torch.sin` has no mode switch and always reads radians, so the code in Step 7 never needs this setting.
- Same quarter turn, two names: sin(90) in DEG = 1, and sin(1.5708) in RAD is about 1.

Test question: a toy wheel moving 45 degrees per word, position 2, TURN = 2 x 45 = 90, written "in degrees". My first rule was "computed = RAD, hand-picked = DEG", which was wrong. After tracing the word "in degrees" next to the 90, I got it: DEG.

---

## 3. Part A: naming the spots (CLOSED AT EXPOSURE LEVEL, my call)

Each wheel makes a pair (sin, then cos). The list is just those pairs one after another.

| Wheel | Its pair |
|---|---|
| wheel 0 | 0.1411, -0.9900 |
| wheel 1 | 0.0300, 0.9996 |

Position-3 list: **[0.1411, -0.9900, 0.0300, 0.9996]**

The spot-number pattern (wheel w owns spot 2w for sin and spot 2w + 1 for cos) was pulled back because it was too much at once. It comes back as real numbers in the Step 7 code.

---

## 4. Part B: the formula in one line (IN PROGRESS)

Two hand lines stacked into one:

**speed = 1 / 10^(4 x wheel / number of wheels)**

| Check | Power | Speed |
|---|---|---|
| 2 wheels, wheel 1 | 4 x 1 / 2 = 2 | 1 / 100 = 0.01 |
| 8 wheels, wheel 6 (my answer) | 4 x 6 / 8 = 3 | 1 / 1000 = 0.001 |

**The four-job chain for every wheel:**

| Job | What it does | Recipe |
|---|---|---|
| 1. speed | how fast this wheel turns | 1 / 10^(4 x wheel / number of wheels) |
| 2. TURN | how far around we've gone | position x speed |
| 3. HEIGHT | wheel's first spot | sin(TURN) |
| 4. SIDEWAYS | wheel's second spot | cos(TURN) |

My answer: 2 wheels, wheel 1, position 4.

| Job | Math | Result |
|---|---|---|
| speed | 1 / 10^(4 x 1 / 2) = 1 / 100 | 0.01 |
| TURN | 4 x 0.01 | 0.04 |
| HEIGHT | sin(0.04) | 0.0400 |
| SIDEWAYS | cos(0.04) | 0.9992 |

**Where we stopped:** the 10 and the 4 in the speed formula always travel together, since 10^4 = 10,000. The real formula packs them into the single number 10,000 and puts the wheel part (a fraction) in the power spot, like 10,000^(1/2). I said I do not know what a fractional power means and need it taught from scratch. That is the first thing next stream.

---

## Key rules from today

| Idea | One line |
|---|---|
| DEG vs RAD | The unit attached to the number picks the mode. The formula uses radians. |
| One wheel | speed, then TURN = position x speed, then sin = HEIGHT, cos = SIDEWAYS, side by side. |
| List | Pairs one after another, 2 spots per wheel, so spots = 2 x wheels. |
| One-line speed | speed = 1 / 10^(4 x wheel / number of wheels) |
| Rounding | Round to the number of decimals asked, never chop. |

---

## What is left

- **Step 6:** part B (fractional power, then the real formula with every symbol mapped to small numbers), part C (formal phrasing: frequency, wavelength, d_model, 10000).
- **Step 7:** the code (position table with torch, add it to embeddings, check shapes).
- Then: encoder-decoder, modern improvements (Flash Attention / KV caching / MoE), Dataset gap-fill, and Project 3.

## Next stream starts with

A quick recap with the numbers on screen, then fractional powers taught from scratch, one idea at a time.
