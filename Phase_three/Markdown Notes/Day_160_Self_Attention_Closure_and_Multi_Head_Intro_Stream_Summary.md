# Day 160: Self-Attention Closure + Multi-Head Attention Intro

Stream summary | Wednesday, October 21, 2026 | AI Engineering for 365 Days

**Category path:** Phase 3 → The Transformer Architecture → Self-Attention (d_k step, now CLOSED) → Multi-Head Attention (started)

---

## 1. Closing the d_k step (Self-Attention)

**The problem from Day 159:** you divided by 1.732 (the square root of 3). The arithmetic was right, but the 3 was the **word count**, not d_k.

**The label:**

| Term | Meaning | In `torch.Size([3, 2])` |
|---|---|---|
| 3 | the ROWs = one KEY per word = the word count | NOT d_k |
| 2 | the COLUMNs = how many numbers sit inside ONE KEY | **d_k = 2** |

Your answer (in words): the 3 counts the rows, the 2 counts the columns, d_k is the 2, and the old square root of 3 came from the rows. **Correct.** Sharper reason: d_k is the length of ONE KEY. A KEY like [3, 1] has 2 numbers in it. That reason still holds when the table is (50, 64).

**The edit:** in `Chain_Practice_One.py`, `/ 1.732` became `/ 1.4142` (the square root of d_k = 2).

**Your real output vs the cross-check:**

| | Your real output | Cross-check |
|---|---|---|
| RAW SCOREs | [7.0711, 2.8285, 5.6569] | [7.0711, 2.8284, 5.6569] |
| WEIGHTs | [0.7952, 0.0114, 0.1933] | about [0.795, 0.011, 0.193] |
| NEW VALUE | [3.4429, 1.6362] | about [3.44, 1.64] |

**What the shrink did (your own numbers):**

| | Without shrink (Day 159) | With shrink (Day 160) |
|---|---|---|
| WEIGHTs | [0.8789, 0.0022, 0.1189] | [0.7952, 0.0114, 0.1933] |

Word 1's WEIGHT dropped and word 2's rose. The shrink flattens the WEIGHTs **before** e^ can blow them apart. That is its job, and the shrink goes BEFORE softmax.

**The full chain (CLOSED):**
RAW SCORE → divide by √d_k → e^ → divide by the SUM of the e^ numbers → WEIGHT → x VALUE → NEW VALUE

**Free notes (not gaps):**
- 2.8285 vs 2.8284: 1.4142 is √2 rounded (true value 1.41421356...), so one digit nudges. Not a bug.
- Sum 0.9999999403953552: float32 noise (about 7 digits stored). Nothing was chopped.
- The calculator prediction was skipped. Noted, not chased, since the real output landed on 7.0711.
- Three stale comments remain in `Chain_Practice_One.py`:
  1. "q_1 = [2, 4] 2 Rows and 3 Columns": q_1 is ONE list, so it has no ROWs or COLUMNs. It prints `torch.Size([2])`.
  2. "0.4545 + 0.1818 + 03636": plain shares from the skipped e^ step, not real WEIGHTs.
  3. The bottom hand-math block ([3.6477, 1.7666]): belongs to the unscaled run.

---

## 2. Multi-Head Attention (started)

You had never seen it, so it was taught from scratch, problem first.

### 2a. The problem: ONE reading blurs

One set of W_Q, W_K, W_V = ONE reading of the sentence = ONE row of WEIGHTs that adds to 1.

EXAMPLE ONLY (TROPHY sentence): "it" needs the noun (trophy) AND the describing word (big).

| Word | VALUE |
|---|---|
| trophy | [9, 0] |
| big | [0, 9] |

With one reading splitting 0.5 / 0.5: NEW VALUE = 0.5 x [9, 0] + 0.5 x [0, 9] = **[4.5, 4.5]**, a blur.

### 2b. Why the blur loses information

Many different mixes give the same list:

| Mix | Result |
|---|---|
| 0.5 x [9, 0] + 0.5 x [0, 9] | [4.5, 4.5] |
| 0.5 x [8, 1] + 0.5 x [1, 8] | [4.5, 4.5] |

You checked this on the calculator. You first computed only ONE word's CONTRIBUTION (0.5 x 8 = 4) and thought my table was wrong. Then you traced it: each spot of the answer gets a CONTRIBUTION from **BOTH** words, then they are **added** (0.5 x 1 + 4 = 4.5). Same "multiply THEN add" you explained unprompted on Day 159.

### 2c. The fix: several heads in parallel

Each head has its OWN W_Q, W_K, W_V.
- Head A (about 1.0 on trophy) → NEW VALUE [9, 0]
- Head B (about 1.0 on big) → NEW VALUE [0, 9]
- Put them side by side: **[9, 0, 0, 9]**

You answered that [9, 0, 0, 9] is the list that lets you recover trophy's VALUE. **Correct.** Sharper reason: nothing got **added across words**, so trophy's VALUE sits untouched in spots 1-2 and big's in spots 3-4.

Honest note: the "jobs" (noun finder, describer) were only to make the example readable. In a real model nobody assigns jobs. The optimizer nudges each head's MATRIX NUMBERS and the heads specialize on their own.

**Formal phrasing, mapped:**

*"Multi-head attention runs several attention heads in parallel, each with its own learned projections W_Q, W_K, W_V, and concatenates their outputs."*

| Formal phrase | Plain meaning |
|---|---|
| several attention heads | several readings |
| in parallel | all at the same time |
| own learned W_Q, W_K, W_V | each head has its own MATRIX NUMBERS the optimizer nudges |
| concatenates their outputs | put the NEW VALUEs side by side: [9, 0] and [0, 9] → [9, 0, 0, 9] |

### 2d. The list got longer: head size

Problem (EXAMPLE ONLY): lists of 4 numbers and 2 heads. If every head keeps the full length 4, side by side that is 8 numbers, which no longer fits the next layer (it expects 4).

Fix: each head works on a smaller piece. Head size = list length / number of heads, so 4 / 2 = 2, and 2 + 2 = 4 again.

**Your task:** lists of 6 numbers, 3 heads.
- Numbers inside ONE KEY of each head: 6 / 3 = **2**. ✔
- Final list after the heads go side by side: **6** numbers (3 heads of 2). ✔
- Free note: the final list for ONE word is a single list, so it prints `torch.Size([6])`. It has no COLUMNs (same single-list slip as the stale comment above).

**Formal phrasing, mapped:** *d_k = d_model / h*

| Symbol | Plain meaning | Your numbers |
|---|---|---|
| d_model | how many numbers are in each word's list | 6 |
| h | the number of heads | 3 |
| d_k | numbers inside ONE KEY of one head | 6 / 3 = 2 |

### 2e. Where we stopped (tired stop, not a gap)

The idea in progress: how does ONE head turn a list of 6 into a list of 2?

You already know list x matrix: each COLUMN of the matrix is one RECIPE and gives one number of the answer, and a recipe needs one matching spot for every number in the list, so the matrix needs one ROW per list number.

EXAMPLE ONLY: a list of 5 becoming a list of 4 needs a matrix of **5 ROWs x 4 COLUMNs** (4 numbers out = 4 recipes = 4 COLUMNs; each recipe uses all 5 list numbers = 5 ROWs).

**Your question for next stream (still open):** for ONE head, W_Q must take a word's list of 6 numbers and give a QUERY of 2 numbers. What are the ROWs x COLUMNs of that W_Q, and which count is the ROWs and why?

---

## 3. Sentences to own

- d_k = how many numbers sit inside ONE KEY. It is NOT the word count.
- The shrink (divide by √d_k) goes BEFORE softmax.
- One reading adds everything into the same spots, so the pieces cannot be separated again. Several heads side by side keep each piece in its own spots.
- Each head has its own W_Q, W_K, W_V. Nobody assigns jobs; the optimizer nudges the MATRIX NUMBERS.
- Head size: d_k = d_model / h.
- A single list has no ROWs or COLUMNs. `torch.Size([6])` is just a count.

## 4. Files

- `Chain_Practice_One.py`: divisor edited to `/ 1.4142`, run, output matched the cross-check. Three stale comments still to tidy (optional, free).

## 5. Where we are

- **Self-Attention: CLOSED** (including the d_k step).
- **Multi-Head Attention: in progress.** Done: why one reading blurs, several heads in parallel, concatenation, head size d_k = d_model / h. Left: per-head matrix shapes (question above), code, joining heads with `torch.cat`, the output matrix that mixes the heads, a typed practice file.
- After Multi-Head: Positional Encoding, Encoder-Decoder, Modern Improvements (Flash Attention, KV caching, MoE), then the Dataset class gap-fill, then Project 3 (basic transformer from scratch). Reading the paper happens off-stream.

## 6. Copyright note

Everything used today was hand-invented: toy lists, the trophy/big VALUEs, small matrices, calculator arithmetic. Nothing from the paper, no external datasets.
