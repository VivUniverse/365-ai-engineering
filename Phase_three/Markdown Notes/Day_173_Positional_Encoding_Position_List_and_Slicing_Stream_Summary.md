# Day 173 — Positional Encoding: Position List, Spots, and Slicing (Stream Summary)

**Series:** AI Engineering for 365 Days
**Category:** Phase 3 → Transformer Architecture → Positional Encoding → Step 7 (the code) → piece 4

---

## 0. Where we started (recap)

| Piece | What it does | Your real numbers |
|---|---|---|
| 1. `torch.arange` | Makes the list of positions | positions 0, 1, 2, 3 |
| 2. Speeds | One speed per wheel | 2 wheels: [1.0000, 0.0100] |
| 3. `torch.outer` | TURN = position x speed, for every position and wheel | shape [4, 2] |
| 4. sin and cos into the position list | One TURN in, two numbers out: sin = HEIGHT, cos = SIDEWAYS | TURN 0.5 gives 0.4794 and 0.8776 |

Position-3 list (2 wheels): **[0.1411, -0.9900, 0.0300, 0.9996]**

---

## 1. How long is ONE position's list?

**Rule:** one WHEEL gives 2 numbers (HEIGHT = sin, SIDEWAYS = cos). One position's list holds the 2 numbers from EVERY wheel.

**List length = 2 x number of wheels.**

| | wheel 0 | wheel 1 |
|---|---|---|
| Position 3 | HEIGHT 0.1411, SIDEWAYS -0.9900 | HEIGHT 0.0300, SIDEWAYS 0.9996 |

2 wheels x 2 numbers = 4 numbers.

**Your answers:**
- 5 wheels, each gives 2 numbers: 2 x 5 = **10** (correct).
- A sentence of 9 words, still 5 wheels: **10** per position (correct). 9 positions means 9 lists, each 10 long. The number of positions never changes the length of one list.

**Status: CLOSED.** Wording note: the list isn't "made of 5 wheels", it holds the 2 numbers from each of the 5 wheels.

---

## 2. Which SPOT does each number go in?

| spot | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| number | 0.1411 | -0.9900 | 0.0300 | 0.9996 |
| which wheel | wheel 0 | wheel 0 | wheel 1 | wheel 1 |
| which job | HEIGHT (sin) | SIDEWAYS (cos) | HEIGHT (sin) | SIDEWAYS (cos) |

- HEIGHT sits in the **even** spots (0, 2, 4, ...).
- SIDEWAYS sits in the **odd** spots (1, 3, 5, ...).
- Wheel w puts HEIGHT in spot **2 x w** and SIDEWAYS in spot **2 x w + 1**.

**Your check:** a model with 6 wheels (12 spots), spot 7. You counted 0 = height, 1 = sideways, ... and got **SIDEWAYS** (correct). The owner is **wheel 3** (2 x 3 + 1 = 7).

You don't need to memorize this rule. The code does the placing.

**Status: CLOSED.**

---

## 3. NEW SYNTAX: slicing with a step

```python
spots = ["A", "B", "C", "D", "E", "F"]
```

Syntax: `spots[start : stop : step]`

| code | start | stop | step | result |
|---|---|---|---|---|
| `spots[0::2]` | 0 | blank = go to the end | 2 (every second one) | `['A', 'C', 'E']` |
| `spots[1::2]` | 1 | blank = go to the end | 2 (every second one) | `['B', 'D', 'F']` |

Your own guess was a `for` loop with `range`. It's the same idea: `range(0, 8, 2)` counts 0, 2, 4, 6. Python lists have the step built into the square brackets.

**Your check:** `letters = ["P", "Q", "R", "S", "T", "U", "V", "W"]`, so `letters[1::2]` gives **Q, S, U, W** (spots 1, 3, 5, 7). Correct. Python prints it as `['Q', 'S', 'U', 'W']`.

**Status: CLOSED.**

---

## 4. Slicing a TABLE (two slots)

A table has ROWs and COLUMNs, so the brackets need two slots separated by a comma:

`table[ROW slot , COLUMN slot]`

| left of the comma | right of the comma |
|---|---|
| ROW slot | COLUMN slot |

A lone `:` means "take all of them".

EXAMPLE grid:

| | col 0 | col 1 | col 2 | col 3 |
|---|---|---|---|---|
| row 0 | A | B | C | D |
| row 1 | E | F | G | H |
| row 2 | I | J | K | L |

`grid[:, 0::2]` gives row 0: A C, row 1: E G, row 2: I K.

**Your check:** table of 11 to 34, `table[:, 1::2]`

| | col 0 | col 1 | col 2 | col 3 |
|---|---|---|---|---|
| row 0 | 11 | 12 | 13 | 14 |
| row 1 | 21 | 22 | 23 | 24 |
| row 2 | 31 | 32 | 33 | 34 |

Result: **[12, 14], [22, 24], [32, 34]** (correct on the second try).

- Your first answer read the comma as splitting the *result* into a "first list" and a "second list". The comma splits the *instruction* into a ROW slot and a COLUMN slot.
- Rows are numbered from 0 (rows 0, 1, 2).
- The code is `1::2` with two colons. `1:2` is different syntax.

**Status: CLOSED.**

---

## 5. Slicing on the LEFT of an `=` means "put numbers into those spots"

Until now slicing sat on the right of `=`, which reads values. On the left it **writes** values into those spots.

| piece | shape | where it goes |
|---|---|---|
| `torch.sin(turn_table)` (all HEIGHTs) | [positions, wheels] | the even COLUMNs, `[:, 0::2]` |
| `torch.cos(turn_table)` (all SIDEWAYSs) | [positions, wheels] | the odd COLUMNs, `[:, 1::2]` |

The shapes match, so it fits. If they didn't match, Python would give an error.

---

## 6. The code you typed and ran

File: `Positional_encoding_practice_three.py`

```python
import torch

num_wheels = 4
num_positions = 2

wheels = torch.arange(num_wheels)
ratio = wheels / num_wheels
speed = 1/10000 ** ratio

positions = torch.arange(num_positions).float()
turn_table = torch.outer(positions, speed)

position_list = torch.zeros([num_positions, 2 * num_wheels])

position_list[:, 0::2] = torch.sin(turn_table)
position_list[:, 1::2] = torch.cos(turn_table)

print(turn_table)
print(position_list)
print(position_list.shape)
```

(You used 4 wheels and 2 positions, the reverse of the file I pasted. The code is correct.)

**Your real output:**

```
tensor([[0.0000, 0.0000, 0.0000, 0.0000],
        [1.0000, 0.1000, 0.0100, 0.0010]])
tensor([[0.0000e+00, 1.0000e+00, 0.0000e+00, 1.0000e+00, 0.0000e+00, 1.0000e+00,
         0.0000e+00, 1.0000e+00],
        [8.4147e-01, 5.4030e-01, 9.9833e-02, 9.9500e-01, 9.9998e-03, 9.9995e-01,
         1.0000e-03, 1.0000e+00]])
torch.Size([2, 8])
```

**Reading it:**

| | wheel 0 (TURN) | wheel 1 | wheel 2 | wheel 3 |
|---|---|---|---|---|
| Position 0, TURN | 0 | 0 | 0 | 0 |
| Position 0, list (HEIGHT, SIDEWAYS per wheel) | 0, 1 | 0, 1 | 0, 1 | 0, 1 |
| Position 1, TURN | 1 | 0.1 | 0.01 | 0.001 |
| Position 1, list (HEIGHT, SIDEWAYS per wheel) | 0.8415, 0.5403 | 0.0998, 0.9950 | 0.0100, 0.99995 | 0.0010, 1.0000 |

(`9.9833e-02` means 0.0998, and `1.0000e-03` means 0.001.)

**`torch.Size([2, 8])` = [ROWs, COLUMNs] = [positions, spots]:**
- 2 ROWs = 2 positions (`num_positions`)
- 8 COLUMNs = 2 numbers per wheel x 4 wheels (list length)

Changing the number of positions did not change the list length. That is the exact slip from last stream, now shown in real output.

| line | what it does |
|---|---|
| `torch.zeros([num_positions, 2 * num_wheels])` | makes an empty [2, 8] table of zeros to fill |
| `position_list[:, 0::2] = torch.sin(turn_table)` | puts the 4 HEIGHT numbers of each ROW into COLUMNs 0, 2, 4, 6 |
| `position_list[:, 1::2] = torch.cos(turn_table)` | puts the 4 SIDEWAYS numbers of each ROW into COLUMNs 1, 3, 5, 7 |

**Piece 4 status: CLOSED** (code ran and the output matches the hand numbers).

---

## 7. Status board

| Item | Status |
|---|---|
| List length = 2 x wheels | CLOSED |
| Spot rule (even = HEIGHT, odd = SIDEWAYS; wheel w owns 2w and 2w+1) | CLOSED (exposure level) |
| Slicing with a step | CLOSED |
| Slicing a table `[ROW slot, COLUMN slot]` | CLOSED |
| Piece 4: code that fills the position list | CLOSED |
| In your own words: what does `position_list[:, 1::2] = torch.cos(turn_table)` do? | **PENDING: you said you need it taught from scratch. First thing next stream.** |
| Piece 5: add the position list to the embeddings, check shapes | NEXT |
| Part C: formal names (frequency, wavelength, d_model, 10,000) | LAST |

**Positional Encoding: 2 steps left** (piece 5 and part C), plus the from-scratch re-teach of the line above.

After Positional Encoding come 3 pieces before Project 3: encoder-decoder / cross-attention, modern improvements (Flash Attention, KV caching, MoE), and the Dataset gap-fill.

---

## 8. Free notes to tidy (not gaps)

- Skipped the one-sentence reasons on the `qsuw` answer and the "which wheel owns spot 7" half. Not chased.
- Rows are numbered from 0.
- `1::2` has two colons. `1:2` is different.
- The 8 in `[2, 8]` is 2 numbers x 4 wheels, not "num_wheels x wheels".
- Stream safety: your terminal output shows your Windows user-folder path. Type `cls` before going live and crop pasted output.

---

## 9. Next stream (Day 174)

1. Motivating opener, trigger, stream-safety flag, quick recap with these numbers on screen.
2. Re-teach `position_list[:, 1::2] = torch.cos(turn_table)` from scratch, using your own real output above.
3. Piece 5: add the position list to the embeddings and check the shapes.
4. Part C: formal names mapped onto your own code.
