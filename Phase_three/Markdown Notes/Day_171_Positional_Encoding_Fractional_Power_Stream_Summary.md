# Day 171: Positional Encoding, Fractional Powers + the First Code

**Series:** AI Engineering for 365 Days
**Where:** Phase 3 → The Transformer Architecture → Positional Encoding → Step 6 (the formula) finished its Part B, Step 7 (the code) started
**Copyright note:** every number, table and line of code below was made by hand for this series. Nothing comes from the 2017 paper.

---

## 1. Where this fits

| Step | What | Status after Day 171 |
|---|---|---|
| 1-5 | order problem, add a position list, small AND unique, sine + cosine PAIR, different wheel speeds | CLOSED earlier |
| 6 | the formula | Part B CLOSED today (fractional power + the real speed formula). Part C (formal names) moved to AFTER the code, so you meet the names on code you already built |
| 7 | the code | piece 1 CLOSED, piece 2 CLOSED at exposure level, piece 3 started |

**Count left in Positional Encoding:** 3 code pieces (3, 4, 5) + part C.

---

## 2. Recap that opened the stream

| # | Idea | Numbers |
|---|---|---|
| 1 | Attention can't tell word order, so a position list is ADDED to the embedding before W_Q / W_K / W_V | different list in = different KEY out |
| 2 | Each wheel makes a PAIR (HEIGHT = sin, SIDEWAYS = cos), kept side by side | one tag alone collides, the pair doesn't repeat inside one full turn |
| 3 | TURN = POSITION x speed, in radians | the unit attached to the number picks the calculator mode ("in degrees" = DEG, TURN = RAD) |
| 4 | speed = 1 / 10^(4 x wheel / number of wheels), wheel counted from 0 | 2 wheels: wheel 0 → 1, wheel 1 → 0.01 |
| 5 | Four-job chain: speed → TURN → HEIGHT → SIDEWAYS | position 4, wheel 1: speed 0.01, TURN 0.04, HEIGHT 0.0400, SIDEWAYS 0.9992 |

---

## 3. Step 6, Part B: the fractional power (CLOSED)

**The problem:** the real formula writes the wheel-1-of-2 speed as 10,000 raised to a FRACTION. Your recipe gave 10^2 = 100 for the same wheel. Same wheel, different packing.

### 3.1 A power of 1/2 is a square root

| Written as | Means | Check |
|---|---|---|
| 49^(1/2) | the number that times itself gives 49 | 7 x 7 = 49, so **7** |
| 10,000^(1/2) | the number that times itself gives 10,000 | 100 x 100 = 10,000, so **100** |

Your calculator screenshots: `49 ^ 0.5 = 7` and `10000 ^ 0.5 = 100`. The 100 is the same 100 your recipe gave for wheel 1 of 2.

### 3.2 The bottom number = how many equal copies

| Written as | Means | Check |
|---|---|---|
| 10,000^(1/4) | the number that, 4 copies multiplied, gives 10,000 | 10 x 10 x 10 x 10 = 10,000, so **10** |
| 81^(1/4) (example only) | 4 copies multiplied give 81 | 3 x 3 x 3 x 3 = 81, so **3** |

Your recipe for 4 wheels, wheel 1: power 4 x 1 / 4 = 1, so 10^1 = 10, speed 1 / 10 = 0.1. Same 10.

### 3.3 The top number = how many copies you KEEP (exposure level)

10,000 is built from 4 copies of 10. 10,000^(3/4) keeps 3 of the 4 copies:

| Line | Math | Result |
|---|---|---|
| all 4 copies | 10 x 10 x 10 x 10 | 10,000 |
| keep 3 copies | 10 x 10 x 10 | **1,000** |

Your calculator: `10000 ^ 0.75 = 1,000`. The recipe gave 10^3 = 1,000 for 4 wheels, wheel 3. Match.

You will never compute these by hand, and you don't have to. The shape to keep: **bottom number = how many equal copies, top number = how many you keep.** The code computes the numbers.

### 3.4 The real speed formula, in your own variables

**speed = 1 / 10,000^(wheel / number of wheels)**

| Setup | wheel / number of wheels | 10,000 to that power | speed = 1 / that |
|---|---|---|---|
| 2 wheels, wheel 0 | 0 / 2 = 0 | 1 | 1 |
| 2 wheels, wheel 1 | 1 / 2 | 100 | 0.01 |
| 4 wheels, wheel 1 | 1 / 4 | 10 | 0.1 |
| 4 wheels, wheel 3 | 3 / 4 | 1,000 | 0.001 |

All four match your earlier recipe, 10^(4 x wheel / number of wheels). Rest of the chain unchanged: TURN = position x speed, HEIGHT = sin(TURN), SIDEWAYS = cos(TURN).

### 3.5 How to type a power

| Where | How |
|---|---|
| Windows Calculator (Scientific) | base, then the **x^y** button (left column, same row as 7 8 9), then the power as a decimal (0.5, 0.25, 0.75), then = |
| Python | `**` (two stars). In Python, `^` is NOT a power |

Calculator gotcha from today: the line above the answer tells you which operation ran. Two screenshots read `49 ÷ 0.5 = 98` and `0.5 ÷ 49 = 0.0102...`, which are correct divisions but not powers. Check that the small line says `^`.

---

## 4. Step 7, the code

### Piece 1: `torch.arange` (CLOSED)

```python
import torch

positions = torch.arange(4)
print(positions)
print(positions.shape)
```

Your prediction (correct, no typing): the numbers 0, 1, 2, 3, size 4. Python shows `tensor([0, 1, 2, 3])` and `torch.Size([4])`. The number inside `arange` is HOW MANY numbers you get. It counts from 0, so the last one is one less. A single list has no ROWs or COLUMNs.

You also guessed `torch.sin` = HEIGHT and `torch.cos` = SIDEWAYS. Right, and both read radians.

### Piece 2: the speeds list (CLOSED at exposure level)

```python
import torch

num_wheels = 2
wheels = torch.arange(num_wheels)
ratio = wheels / num_wheels
speeds = 1 / 10000 ** ratio

print(wheels)
print(ratio)
print(speeds)
```

The code lines are the calculator steps you did by hand, in the same order, for every wheel at once:

| Step | By hand (wheel 1 of 2) | In the code |
|---|---|---|
| 1 | 1 ÷ 2 = 0.5, the number you typed after x^y | `ratio = wheels / num_wheels` |
| 2 | 10000, x^y, 0.5, = gives 100 | `10000 ** ratio` |
| 3 | 1 ÷ 100 = 0.01 | the `1 /` in front |

`ratio` is only a NAME for the 0.5 (the fraction in the power spot). Python does `**` first, then `1 /`.

**Correct output for this file should be:** 2 numbers per list: `tensor([0, 1])`, `tensor([0.0000, 0.5000])`, `tensor([1.0000, 0.0100])`.

**Your real run (file `Positional_encoding_practice_one.py`):**

```
tensor([0, 1, 2, 3])
tensor([0.0000, 0.5000, 1.0000, 1.5000])
tensor([1.0000e+00, 1.0000e-02, 1.0000e-04, 1.0000e-06])
```

Reading it: your first two numbers in each list match the hand numbers exactly (ratio 0, 0.5, speeds 1, 0.01). But 2 wheels should print 2 numbers, and yours printed 4. The ratio steps by 0.5 (that is "divided by 2"), so the likely cause is a `wheels` line still reading `torch.arange(4)` from piece 1 while `num_wheels` is 2. Your file's code was not pasted, so this is unconfirmed. **Open loose end, not a graded question:** compare your file with the pasted code above, line by line.

`e-02` means "move the decimal point 2 places left": `1.0000e-02` = 0.01, `1.0000e-04` = 0.0001.

### Piece 3: the TURN table (STARTED, shape question still open)

For 4 words and 2 wheels, every TURN = POSITION x speed:

| POSITION | wheel 0 (speed 1) | wheel 1 (speed 0.01) |
|---|---|---|
| 0 | 0 x 1 = 0 | 0 x 0.01 = 0 |
| 1 | 1 x 1 = 1 | 1 x 0.01 = 0.01 |
| 2 | 2 x 1 = 2 | 2 x 0.01 = 0.02 |
| 3 | 3 x 1 = 3 | 3 x 0.01 = 0.03 |

One ROW per position, one COLUMN per wheel. The code will need ONE brand-new piece of syntax to build this whole table at once.

**Unanswered at the stop:** "What shape does this table have, as ROWs x COLUMNs?" You said you didn't know what it means and asked to have it taught from scratch. That is how it will go next stream, with no penalty.

---

## 5. Lessons and corrections from today

| What happened | Takeaway |
|---|---|
| Pressed ÷ instead of x^y (twice) | read the small line above the answer; x^y is the power button |
| "Use the 10 you already found" was an unclear instruction (my miss) | every question must restate its numbers and where they came from |
| Where-does-`ratio`-come-from answer stacked four ideas, so "I did not understand" | one idea per message; a table that maps the calculator steps onto the code fixed it |
| Skipped typing the proof line and skipped predictions (twice) | free notes, not chased; the run exposed the 4-vs-2 mismatch |
| Pasted terminal output with the Windows user-folder path | your call whether public; `cls` before the next run, or crop the path line |

---

## 6. What you know, and what is at exposure level

**Solid today:** square root (49 = 7 x 7); power 1/2 = square root; power 1/4; typing a power in the calculator; `torch.arange(4)` gives 0, 1, 2, 3 with shape 4; `torch.sin` = HEIGHT, `torch.cos` = SIDEWAYS.

**Exposure level (you said so, and it's honored):** the top number of a fraction (3/4 = keep 3 of 4 copies); the real speed formula 1 / 10,000^(wheel / number of wheels); the speeds code (`ratio`, `10000 **`, `1 /`, doing it for the whole list at once); `e-02` notation. These come back as real numbers in the code, with one own-words check later.

**Still open from earlier:** the "pairs one after another" list idea, the spot-number rule (wheel w owns spot 2w = sin, spot 2w+1 = cos, taught as real numbers in code), and the HEADS-UP that the 90/30/10/1 degree wheels were hand-picked toy wheels (the real recipe's repeats are not whole numbers).

---

## 7. Next stream (Day 172): plan

1. Motivating opener, trigger `SENSEII, I'm live!!`, stream-safety flag (terminal path, `cls`), recap with numbers on screen.
2. Category: Step 7 → piece 3. Teach ROWs x COLUMNs for the TURN table from scratch, one idea, then one question.
3. The one new piece of syntax that builds the whole TURN table at once. Full code pasted fresh into a named file; you type it, run it, explain it, and send code + real output.
4. Piece 4 (sin and cos into the position list), piece 5 (add it to the embeddings, check shapes), then part C (frequency, wavelength, d_model, 10,000) on the code you built.
5. After the code: one own-words check each on the slow wheel (KEY different) and the fractional power.

**Rest well. Today you took a brand-new idea (fractional powers) from "I don't know it" to the real formula in one stream.**
