# Day 193: Causal Mask (Part C) Stream Summary

**Category:** Phase 3 → Project 3 (generate) → Step 4 (one block in code) → **Part C (the causal mask)**
**Day number:** 193 (his count; the earlier transfer prompt had labeled this stream Day 194)
**Ended:** exhausted, Part C is ONE piece short of closed.

All examples this stream were hand-invented toy numbers and the toy sentence "the bird sings", so the copyright-free rule holds.

---

## Status at a glance

| Piece of Part C | Status | File |
|---|---|---|
| The causal rule in words | CLOSED | (none) |
| The mask grid with `torch.tril` | CLOSED (typed, run) | `Causal_Mask_Step4.py` |
| Why hide BEFORE softmax | CLOSED | (none) |
| `masked_fill` | CLOSED (typed, run) | `Masked_Fill_Step4.py` |
| `mask == 0` (1/0 mask → True/False grid) | CLOSED (typed, run) | `Mask_To_Hide_Step4.py` |
| Fill with `float('-inf')`, then softmax, in code | **NEXT, not started** | (none yet) |

| Count | Number |
|---|---|
| Project 3 steps | 7 total, 3 closed, **4 remaining** (Steps 4, 5, 6, 7) |
| Step 4 parts | 5 total, A and B closed, **3 remaining** (C open, D, E) |

---

## 1. Recap at the open (Part B, closed), on the word [5, 2]

| Line | What happens | Numbers |
|---|---|---|
| feed-forward | same small MLP on the word | [5, 2] → [5, 12] |
| residual add | word + feed-forward output | [5, 2] + [5, 12] = [10, 14] |
| layer norm | average 12, centered [-2, 2], spread 2 | [10, 14] → [-1, 1] |
| `nn.LayerNorm(n)` | n = the LAST number of the shape | [4, 5] → `nn.LayerNorm(5)` |

---

## 2. What "causal" means

- "Causal" comes from "cause": a cause comes BEFORE its effect.
- In text: **earlier words can influence later words, never the reverse.**
- For the writer (the decoder): when it writes a word, it may look at the words already written and at the word it is on. Words after it do not exist yet.

**Example only, "the dog runs":**

| The writer is on | Spot | May look at | Hidden |
|---|---|---|---|
| the | 0 | the | dog, runs |
| dog | 1 | the, dog | runs |
| runs | 2 | the, dog, runs | nothing |

**His check, "the bird sings", writer on "bird" (spot 1):** sees "the" and "bird", "sings" is hidden. CORRECT. (Free note: "sings", not "sing".)

---

## 3. The mask as a grid, and `torch.tril`

- The code cannot read a sentence, so the mask is a grid: one LINE per word the writer is on, one COLUMN per word it might look at. **1 = may look, 0 = hidden.**
- `torch.ones(3, 3)` makes a grid of 1s (decimal numbers by default).
- `torch.tril(grid)` ("triangle, lower") keeps the lower-left staircase, including the edge, and turns everything above it into 0.

**File `Causal_Mask_Step4.py`:**

```python
import torch

grid = torch.ones(3, 3)
mask = torch.tril(grid)

print(grid)
print(mask)
```

- His written prediction: `[[1, 0, 0], [1, 1, 0], [1, 1, 1]]`. CORRECT.
- Real output: `grid` all `1.`, `mask` = `[[1., 0., 0.], [1., 1., 0.], [1., 1., 1.]]`. Right file; 2 prints of 3 lines = 6 lines.
- The dots (`1.`, `0.`) are the decimal-number clue: `torch.ones` makes decimals and `torch.tril` keeps them.
- His own words: `torch.tril` replaced 1s with 0s on the spots the writer cannot see; the line with all 1s did not change because the writer sees all words there. CORRECT. He said a long written answer is tedious: short answers are fine.

**Reusable TEST:** line k of the mask (counting from 0) has k + 1 ones.

| Formal piece | What it means in his code |
|---|---|
| "causal" | earlier words influence later words, never the reverse |
| "lower-triangular mask" | the `torch.tril` staircase of 1s and 0s |
| "prevents each position from attending to subsequent positions" | the 0 spots, where a line may not look at later words |

---

## 4. Why hide BEFORE softmax

Softmax divides every e^ number by the SUM of ALL the e^ numbers, hidden word included. So the hidden word has to add 0 to that SUM before the divide.

Scores for [the, bird, sings] with "sings" hidden: RAW SCORES `[3, 1, 2]`.

| Way | e^ numbers | SUM | WEIGHTS for [the, bird, sings] | Add up to |
|---|---|---|---|---|
| A: softmax first, then zero the hidden spot | [20.0855, 2.7183, 7.3891] | 30.1929 | [0.6652, 0.0900, 0.2447] → zero the last → [0.6652, 0.0900, 0] | **0.7552 (broken)** |
| B: put negative infinity on the hidden spot, then softmax | [20.0855, 2.7183, 0] | 22.8038 | [0.8808, 0.1192, 0] | **1.0000** |

- Negative infinity = a number so far below zero that e to that power is exactly 0.
- In Way A, "sings" already put 7.3891 into the SUM, so "the" and "bird" got shares of a bigger total, and zeroing "sings" afterward cannot give those shares back.
- In Way B, e^-inf = 0, so "sings" adds nothing to the SUM and the visible words split all of it.

He asked for the plain explanation instead of guessing, then said "I see, it makes sense now." Closed.

**Reusable TEST:** did the hidden word leave BEFORE the SUM was made? Yes → weights add to 1. No → they do not.

| Formal piece | What it means on his numbers |
|---|---|
| "sets the scores of future positions to negative infinity" | the "sings" spot becomes `-inf` |
| "before the softmax" | before the divide-by-the-SUM step |
| "attention weights are exactly zero" | e^-inf = 0, so "sings" gets WEIGHT 0 and the other two still add to 1 |

---

## 5. `masked_fill` (new syntax, said "I have not")

`new_scores = scores.masked_fill(hide, number)`: wherever `hide` is True, put `number`; wherever False, keep the old number. It builds a NEW tensor and leaves `scores` unchanged.

**File `Masked_Fill_Step4.py`:**

```python
import torch

scores = torch.tensor([[2.0, 7.0, 3.0],
                       [8.0, 1.0, 12.0],
                       [10.0, 11.0, 13.0]])

hide = torch.tensor([[False, True, True],
                     [False, False, True],
                     [False, False, False]])

new_scores = scores.masked_fill(hide, -1)

print(scores)
print(new_scores)
```

Real output:

```
tensor([[ 2.,  7.,  3.],
        [ 8.,  1., 12.],
        [10., 11., 13.]])
tensor([[ 2., -1., -1.],
        [ 8.,  1., -1.],
        [10., 11., 13.]])
```

- His prediction: rule right (True spots become -1). Lines 0 and 2 right. **Line 1 spot 0 was wrong data:** he wrote 2.0 (the first number of line 0) instead of 8.0. Wrong data with a right rule. Brackets skipped to save time = cosmetic.
- **TEST:** every line of `new_scores` is built from the SAME line of `scores` and the SAME line of `hide`.
- `-1` prints as `-1.` because the tensor is decimal (the same dot clue).
- His own words on why the first printed grid still showed 7.0: `masked_fill` does not change `scores` (it hands back a new tensor, stored in `new_scores`). CORRECT.
- Formal: "`masked_fill` returns a new tensor with the masked positions replaced by a given value."

---

## 6. `mask == 0` (turning the 1/0 mask into a True/False grid)

He stopped and asked "what does `mask == 0` do?" BEFORE typing. Good move: my first version was too compressed, so it was rebuilt slowly.

- `==` asks "is this number equal to 0?" on EVERY spot at once, and keeps the True/False answers in a grid of the same shape.
- `mask` itself is not changed; `hide` is a NEW grid.
- In the `torch.tril` mask the 0 spots are the hidden words, so `mask == 0` is True exactly on the spots to hide. That is the True = "hide this spot" that `masked_fill` expects (the OPPOSITE of the mask, where 1 = may look).

**File `Mask_To_Hide_Step4.py`:**

```python
import torch

grid = torch.ones(3, 3)
mask = torch.tril(grid)
hide = mask == 0

print(mask)
print(hide)
```

Real output:

```
tensor([[1., 0., 0.],
        [1., 1., 0.],
        [1., 1., 1.]])
tensor([[False,  True,  True],
        [False, False,  True],
        [False, False, False]])
```

- Matches the `hide` he typed by hand in `Masked_Fill_Step4.py`, line for line. Now the code builds it for any sentence length. Written prediction skipped, not chased ("OHHH yes" = landed).
- Formal: "an element-wise comparison returns a boolean tensor (a boolean mask)."

---

## 7. Slips and free notes (for the record)

| What happened | Type |
|---|---|
| "I have, however I do not remember anything" about `torch.tril` | treated as NEW, taught from a small example |
| "sing" for "sings" | free cosmetic note |
| Line 1 prediction used line 0's first number (2.0 instead of 8.0) | wrong data, right rule; TEST given |
| Said "my prediction is correct" before comparing spot by spot | check line by line before claiming |
| Skipped brackets, pasted terminal text with a chopped first line | cosmetic |
| Skipped the where-did-the-number-come-from and `mask == 0` written predictions | noted, not chased |

---

## 8. Still open

- **Part C, one piece left:** put it together in code: `hide = mask == 0`, fill the hidden spots with `float('-inf')`, run softmax, see WEIGHTS that add to 1 with 0 on the hidden words. Question left unanswered when he stopped: **"Have you seen `float('-inf')` before?"** (I have / I have not).
- **Own-words checks pending, once each, on NEW numbers:** why Way A breaks and Way B works; what `torch.tril` + `mask == 0` + `masked_fill` do together; why `hide` must be True where the mask is 0.
- **Then:** Part D (masked attention in code), Part E (the Block as an `nn.Module` class), then Step 5 (stack blocks + output layer), Step 6 (training loop), Step 7 (generate text).

## 9. Files typed this stream (Phase_three/Python_files)

`Causal_Mask_Step4.py`, `Masked_Fill_Step4.py`, `Mask_To_Hide_Step4.py`
