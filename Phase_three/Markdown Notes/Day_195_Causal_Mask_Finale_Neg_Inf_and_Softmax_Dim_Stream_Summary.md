# Day 195: Causal Mask Finale (`float('-inf')`, Softmax `dim`, Masked Softmax in Code)

**Category path:** Phase 3 → Project 3 (generate) → Step 4 (ONE block in code) → Part C (the causal mask)
**Status at stream end:** Part C **CLOSED**. Step 4: Parts A, B, C closed; D and E remain.
**Day-number note:** the earlier transfer prompt said the next stream was Day 194. VivUniverse said it is Day 195, so his number is used. Next stream = **Day 196**.

---

## 1. Remaining count (end of stream)

| Level | Count |
|---|---|
| Project 3 (7 steps) | 3 closed, **4 remaining** (Steps 4, 5, 6, 7) |
| Step 4 (5 parts) | A, B, C **closed**; **D (masked attention in code) and E (the Block class)** remaining |

---

## 2. What we worked on, in order

### 2.1 Opener and recap
- Exact trigger first try. Recap with numbers: tril mask, `hide = mask == 0`, `masked_fill`, Way A vs Way B.

### 2.2 Refresher: why mask BEFORE softmax (asked by him before the new word)
RAW SCORES (the match numbers) `[3, 1, 2]` for [the, bird, sings], "sings" hidden.

| Step | Way A (softmax first, zero after) | Way B (hide first, then softmax) |
|---|---|---|
| 1. Start | [3, 1, 2] | [3, 1, **-inf**] |
| 2. e to the power of each | [20.0855, 2.7183, 7.3891] | [20.0855, 2.7183, **0**] |
| 3. SUM | 30.1929 | 22.8038 |
| 4. Divide by SUM | [0.6652, 0.0900, 0.2447] | [0.8808, 0.1192, 0] |
| 5. Hide "sings" | zero the last: [0.6652, 0.0900, 0] | already 0 |
| 6. Shares add up to | **0.7552** (BROKEN) | **1.0000** |

- Free note: Way A does NOT crash. It runs and quietly gives wrong numbers.
- **TEST:** did the hidden word leave BEFORE the SUM was made? Yes → shares add to 1. No → they don't.
- His words: "I get a gist of it and practice might enforce it." Closed at exposure level; the own-words check is still pending.

### 2.3 NEW: `float('-inf')`
He had never seen it. Taught from a small example.
- `float('-inf')` = Python's way to write negative infinity. It prints as `-inf`.
- e to the power of: -1 → 0.3679, -10 → 0.0000454, -100 → 3.7e-44, **-inf → exactly 0**. Only `-inf` gives a true 0.
- It lives only in a DECIMAL tensor (same dot rule as `nn.LayerNorm`).

File: `Neg_Inf_Step4.py`
```python
import torch

hidden = float('-inf')
print(hidden)

line = torch.tensor([1.5, 2.5, hidden])
print(line)

shares = torch.softmax(line, dim=0)
print(shares)
```
- First run: he typed `'-int'` (muscle memory) → `ValueError: could not convert string to float: '-int'`. He compared the error text with `'-inf'` and found it himself. He also fixed `lines` → `line` on his own.
- Real output:
```
-inf
tensor([1.5000, 2.5000,   -inf])
tensor([0.2689, 0.7311, 0.0000])
```
- Check by hand: e^1.5 = 4.4817, e^2.5 = 12.1825, SUM 16.6642 → 0.2689 and 0.7311; the `-inf` spot adds nothing → 0.0000. Adds to 1.

### 2.4 Side question: softmax `dim` (CLOSED)
`dim` = which direction softmax runs along. The group of numbers along that direction becomes shares that add to 1.

EXAMPLE grid `[[4.0, 4.0], [0.0, 3.0]]`, shape `[2, 2]`:

| Code | Result grid | Line 0 adds to | Line 1 adds to | Column 0 adds to | Column 1 adds to |
|---|---|---|---|---|---|
| `dim=1` | [[0.5000, 0.5000], [0.0474, 0.9526]] | **1.0000** | **1.0000** | 0.5474 | 1.4526 |
| `dim=0` | [[0.9820, 0.7311], [0.0180, 0.2689]] | 1.7131 | 0.2869 | **1.0000** | **1.0000** |

- `dim=1` → each LINE (across) adds to 1. `dim=0` → each COLUMN (down) adds to 1. `dim=-1` → the LAST spot of the shape (for a grid it is the same as `dim=1`).
- **TEST (two steps):** (1) which group of numbers must add to 1? For attention, the numbers in ONE line. (2) Find that group's spot in the shape (counted from 0) and use it as `dim`.
- His own line: **"we do not guess, rather we pick."** The grids are DIFFERENT for `dim=0` and `dim=1`, and `dim` decides which group adds to 1.
- Slips (free): first said `dim=0` "because the shares are over and not across" (sides flipped); later swapped rows/columns labels. His logic (dim decides the group) was right.
- Cold check not answered: shape `[4, 7]`, each line adds to 1 → `dim=1` (or `-1`); the 7 sits at the last spot. Told to him.
- Formal: "`torch.softmax(x, dim)` normalizes the values along the given dimension so they sum to 1."

### 2.4 Masked softmax in code: `Mask_Softmax_Step4.py` (he ran it as `Mask_SoftMax_Step4.py`; Windows ignores capital letters in file names)
```python
import torch

scores = torch.tensor([[1.5, 4.0, 2.5],
                       [2.0, 2.0, 6.0],
                       [0.5, 1.0, 1.5]])

mask = torch.tril(torch.ones(3, 3))
hide = mask == 0
masked = scores.masked_fill(hide, float('-inf'))
weights = torch.softmax(masked, dim=-1)

print(masked)
print(weights)
```
- He asked for a refresher on the one line `masked = scores.masked_fill(hide, float('-inf'))`. Explained in order: (1) `float('-inf')` makes ONE number, (2) `masked_fill` replaces every True spot of `hide` and keeps False spots, (3) the NEW grid is stored as `masked`. `scores` itself is NOT changed. "Ahh, I see."
- Real output (exact, right file, 6 lines):
```
tensor([[1.5000,   -inf,   -inf],
        [2.0000, 2.0000,   -inf],
        [0.5000, 1.0000, 1.5000]])
tensor([[1.0000, 0.0000, 0.0000],
        [0.5000, 0.5000, 0.0000],
        [0.1863, 0.3072, 0.5065]])
```

| Line | `masked` | e^ of each | SUM | `weights` | Adds to |
|---|---|---|---|---|---|
| 0 | [1.5, -inf, -inf] | [4.4817, 0, 0] | 4.4817 | [1.0000, 0.0000, 0.0000] | 1 |
| 1 | [2.0, 2.0, -inf] | [7.3891, 7.3891, 0] | 14.7782 | [0.5000, 0.5000, 0.0000] | 1 |
| 2 | [0.5, 1.0, 1.5] | [1.6487, 2.7183, 4.4817] | 8.8487 | [0.1863, 0.3072, 0.5065] | 1 |

- Line 0: the first word sees only itself → all the share. Line 1: two equal scores split evenly. Line 2: nothing hidden → plain softmax.
- Re-exposure on his line 1 with Way A: softmax on [2.0, 2.0, 6.0] = [0.0177, 0.0177, 0.9647], zero the last → shares add to about **0.035**. Way B (his file) → **1.0000**.

---

## 3. Formal phrasing (word by word)

| Formal phrase | In his file |
|---|---|
| "Future positions are set to negative infinity before the softmax, so their attention weights are exactly zero." | True spots of `hide` → `masked_fill(hide, float('-inf'))` → `masked` is made first, then `torch.softmax(masked, dim=-1)` → the 0.0000 spots |
| "masked_fill returns a new tensor with the masked positions replaced by a given value." | masked positions = True spots in `hide`; given value = `float('-inf')`; new tensor = `masked` |
| "softmax(x, dim) normalizes the values along the given dimension so they sum to 1." | `dim=-1`: each LINE of `masked` adds to 1 |

---

## 4. Reusable TESTs from this stream
1. **Mask-before-softmax TEST:** did the hidden word leave BEFORE the SUM was made?
2. **`dim` TEST:** which group must add to 1 → find its spot in the shape → that spot is `dim`.
3. **Line TEST (`masked_fill`):** each line of the new grid is built from the SAME line of `scores` and `hide`; `scores` does not change.

---

## 5. Pending / not chased
- **Own-words check (not answered):** what did `-inf` do to the third spot of line 1 before softmax ran, and why does that make the line add to 1?
- Written predictions for `Neg_Inf_Step4.py` and `Mask_Softmax_Step4.py` skipped (not chased).
- `dim` cold check on a new shape (`[4, 7]`) not answered; answer was given.

## 6. Files typed this stream (Phase_three/Python_files)
- `Neg_Inf_Step4.py` (typed, fixed his own typo, output exact)
- `Mask_Softmax_Step4.py` (typed, output exact)

## 7. Next stream (Day 196)
1. Motivating opener, trigger, SHORT recap with numbers (mask grid, `hide`, `masked` line [1.5, -inf, -inf] → weights [1, 0, 0], `dim=-1`, Way A vs B, count).
2. **Part D: masked attention in code.** The attention chain with the mask as the middle step: scores → divide by sqrt(d_k) → mask → softmax → x VALUE. Re-expose the chain with real numbers first.
3. **Part E:** the Block as an `nn.Module` class (holds `nn.Linear`, `nn.ReLU()`, `nn.LayerNorm`). `nn.Module` taught as NEW, small example first.
4. Own-words checks only where they fit (offer once).
