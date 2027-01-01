# Day 187 Stream Summary: The Position List by Hand (Step 3 Part B), Position List in Code Started (Part C)

**Series:** AI Engineering for 365 Days
**Where we are:** Phase 3 (Deep Learning) -> Project 3 (generate: a basic transformer, writer only, hand-invented toy text) -> Step 3 (Embedding + position list)
**Day note:** You called this stream Day 184. The record says it is Day 187 (the previous transfer prompt said "Next is Day 187"), so the files are named Day 187 / Day 188. Rename if you disagree.

---

## 1. What got closed today

**Step 3 Part B (the position list, by hand): CLOSED.**

Step 3 has 4 parts:

| Part | What it is | Status |
|---|---|---|
| A | `nn.Embedding` | CLOSED (Day 186) |
| B | the position list, by hand (formula, speeds, sin/cos) | **CLOSED (Day 187)** |
| C | the position list in code | STARTED (code assigned, not typed yet) |
| D | embedding + position list on the [2, 2] batch | not started |

**2 parts remain in Step 3 (C, D). 5 steps remain in Project 3 (Steps 3 to 7).**

---

## 2. What we worked on, in order

### Opener and recap
- Exact trigger on the first try.
- Recap with numbers: the vocabulary (the 0, cat 1, sleeps 2, dog 3, runs 4, frog 5, jumps 6, bird 7, sings 8; size 9) and `nn.Embedding(9, 6)` (TABLE 9 x 6; LOOKUP `[0,1,2]` -> `[3, 6]`, `[[0,1],[0,3]]` -> `[2, 2, 6]`).

### Re-exposure of the position-3 example table
You asked for a re-explanation of the four lines (spots 0, 1, 6, 7 at position 3). The idea: they are **four lines from ONE row**. Position stays 3; only the **spot** changes. Each line is filled with the same five questions:

| Column | Question | Spot 6, position 3 |
|---|---|---|
| Spot | Which spot am I filling? | 6 |
| sin or cos | Even = sin, odd = cos | 6 is even -> **sin** |
| Speed | Spot is 2w or 2w+1; w picks the pair/speed | 6 = 2 x 3 -> pair 3, speed **0.001** |
| Inside the brackets | position x speed | 3 x 0.001 = **0.003** |
| Value | Calculator, RAD, ROUND 4 decimals | sin(0.003) = **0.0030** |

Spot 7 changes only one thing: odd -> cos(0.003) = 1.0000 (rounded from 0.9999955).

Full position-3 row, d_model 8: `[0.1411, -0.9900, 0.2955, 0.9553, 0.0300, 0.9996, 0.0030, 1.0000]`

### Where does the speed 0.001 come from?
A formula makes every speed:

**speed = 1 / 10000^(w / number of pairs)**, where w = the pair's number (starts at 0) and number of pairs = d_model / 2.

d_model 8 (4 pairs):

| Pair w | w / 4 | 10000^(w/4) | Speed |
|---|---|---|---|
| 0 | 0 | 1 | 1 |
| 1 | 1/4 | 10 | 0.1 |
| 2 | 2/4 | 100 | 0.01 |
| 3 | 3/4 | 1000 | 0.001 |

d_model 4 (2 pairs): speeds 1 and 0.01.
The 10000 is a chosen number (the design's inventors picked it); the speeds fall from 1 to something small, so the last pair changes slowly from spot to spot and the first pair changes fast.

### Will PyTorch find the speed for me?
**No built-in "speed" function.** We type the formula; PyTorch does the arithmetic on the whole list at once:

```python
import torch

d_model = 8
pairs = 4                                  # d_model / 2

w = torch.arange(pairs)                    # the pair numbers: 0, 1, 2, 3
speed = 1 / 10000 ** (w / pairs)           # the formula, typed as code
print(speed)                               # about tensor([1.0000, 0.1000, 0.0100, 0.0010])
```

| Formula piece | Code | Gives |
|---|---|---|
| w | `torch.arange(pairs)` | [0, 1, 2, 3] |
| w / number of pairs | `w / pairs` | [0, 0.25, 0.5, 0.75] |
| 10000^(that) | `10000 ** (w / pairs)` | [1, 10, 100, 1000] |
| 1 / that | `1 / (...)` | [1, 0.1, 0.01, 0.001] |

Each number is worked separately, element by element.

### Two refreshers
- **`torch.arange(n)`** counts from 0 and stops BEFORE n (same rule as slicing): `arange(4)` = `[0,1,2,3]`.
- **d_model** = how many numbers describe ONE word = the length of one word's row. It is (1) the second number in `nn.Embedding(9, 6)`, (2) the length the position row must have so `+` lines up spot by spot, (3) what sets the number of pairs (d_model / 2).
- Formal phrasing: "d_model is the embedding dimension, the length of the vector that represents each token."

You said this cleared everything up and that you enjoy the re-exposure phases because things are easier to remember once you have worked with them before.

### The Part B question: position 4, spot 3
- **Sin or cos?** You said **cos, because 3 is odd**: RIGHT on the first try.
- **Inside the brackets:** your first four calculator screenshots had only the speed inside the brackets (position never used). After one hint you wrote it yourself: **position x speed = 4 x 0.1 = 0.4**. RIGHT.
- **Value:** two more slips, each fixed off one hint:
  1. First screenshot of sin(0.4) was in **DEG** (0.0070), wrong mode.
  2. Second was in RAD but the function was **sin** (0.3894), while your own answer was cos.
  3. Third: **cos(0.4) in RAD = 0.92106... -> 0.9211**. RIGHT. (Rounded, never chopped: chopping gives 0.9210.)
- Side point you raised: "the model picks RAD/DEG, I only call sin/cos." Corrected: `torch.sin` and `torch.cos` always work in radians, so in code nobody picks a mode, but when you check a code result on the calculator, the calculator must be in RAD or the numbers will not match.

### Reusable TEST for any spot in a position row

| Step | Ask | Position 4, spot 3 |
|---|---|---|
| 1 | Even or odd spot? | 3 is odd -> **cos** |
| 2 | Which pair, what speed? | 3 = 2 x 1 + 1 -> pair 1, speed **0.1** |
| 3 | What goes inside the brackets? | position x speed = 4 x 0.1 = **0.4** |
| 4 | Calculator in RAD, ROUND 4 decimals | cos(0.4) = **0.9211** |

### Formal phrasing, mapped word by word
**"Sinusoidal positional encoding adds a fixed, position-dependent vector to each token embedding."**

| Formal words | What it was in your work |
|---|---|
| Sinusoidal | made from sin and cos |
| positional encoding | the position list |
| adds | the `+` that puts the row on the word |
| fixed | made by a formula, never trained |
| position-dependent | position x speed is inside the brackets, so each position gets a different row |
| vector | one row of numbers, d_model long |
| each token embedding | each word's row from `nn.Embedding` |

### Part C started (position list in code)
File assigned: `Position_List_Step3.py` (not typed or run yet):

```python
import torch

d_model = 8
pairs = 4                                  # d_model / 2

w = torch.arange(pairs)                    # the pair numbers: 0, 1, 2, 3
speed = 1 / 10000 ** (w / pairs)           # the formula, typed as code
print(w)
print(w / pairs)
print(10000 ** (w / pairs))
print(speed)
```

---

## 3. Slips noted today (not penalties, just the pattern)
- Put the speed alone inside the brackets (position not used). Fix: inside = position x speed.
- Calculator mode (DEG vs RAD) forgotten; sin vs cos mismatch between answer and what was pressed. Fix: read the top of the screen and the mode label before trusting a number.
- Sent the screenshot without typing the value (cosmetic).

## 4. Left open / unanswered (re-posted fresh next stream)
- Own-words question: what does `10000 ** (w / pairs)` do to the list `w / pairs`, and how does it connect to the "10000^(w/4)" column of the speed table?
- Parked: with d_model 6 (3 pairs, `w = [0, 1, 2]`), what does `w / pairs` give?
- Confirm whether `Position_List_Step3.py` was typed and run.

## 5. Copyright check
Everything today was hand-made: invented numbers, calculator arithmetic, plain PyTorch code. Nothing from the 2017 paper or any outside text was used on screen.

## 6. Count at stream end
- Project 3: 7 steps, 2 closed (Steps 1, 2), **5 remaining** (3 to 7).
- Step 3: A and B closed, **C and D left**.
