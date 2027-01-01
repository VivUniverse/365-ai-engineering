# Day 152 — Softmax `dim` Stream Summary

**Category:** Phase 3 → The Transformer Architecture → Self-Attention (softmax-to-weights step)
**Stream goal:** turn the by-hand bank softmax into PyTorch code. We spent the whole session on `dim`, so the bank code itself is next stream.
**Ended:** honest stop (tired). Not a skip.

---

## Quick recap carried in from Day 151

RAW SCORES 6, 4, 2 → e^x → 403.43, 54.60, 7.389 (total 465.42) → WEIGHTs 0.8668, 0.1173, 0.0159 (add to 1) → x VALUEs 1.0, 5.0, 5.0 → CONTRIBUTIONs → NEW VALUE about 1.53.

---

## What we covered

1. **`torch.softmax` does two things:** it squeezes every number between 0 and 1, AND the numbers it works on together **add up to exactly 1**. The second half is what makes attention WEIGHTs work.
2. **Name collision, two different `dim`s:**
   - `tensor.dim()` (or `.ndim`): asks a tensor "how many dimensions do you have?"
   - `dim=` inside `torch.softmax`: picks the **direction softmax walks**.
3. **A GROUP** = a set of numbers that get added together to make 1. `dim` decides which numbers on the table form a GROUP.
4. **How many `dim` values exist** = how many numbers are inside the shape. Shape `(3, 5)` has two numbers, so `dim` can only be 0 or 1. `dim=5` would crash with "Dimension out of range".
5. **Address rule:** every number has an address `[row, column]`. `dim=N` means softmax walks by changing the Nth address number, and the numbers it passes over form one GROUP.
6. **The two directions, tied to your real printouts:**
   - `dim=0`: softmax walks top to bottom. A GROUP is the numbers stacked on top of each other (a **column**).
   - `dim=1`: softmax walks left to right. A GROUP is the numbers side by side (a **row**).
7. **Why `torch.zeros(2, 3)`:** you could type the same table with `torch.tensor`. Zeros save typing, and with every score tied at 0, e^0 = 1 for all of them, so softmax splits the total into equal slices. The output tells you the GROUP size: 0.5000 = 2 numbers shared, 0.3333 = 3 numbers shared.
8. **Rounding gap again:** 0.3333 + 0.3333 + 0.3333 = 0.9999 on paper, but PyTorch holds more digits inside and only displays four. Same family as 2.718 vs e.

---

## Your code and real output

File: `Phase_three/Python_files/Softmax_dim_practice.py`

```python
import torch

table = torch.zeros(2, 3)
print(table)
print(torch.softmax(table, dim=0))
print(torch.softmax(table, dim=1))
```

```
tensor([[0., 0., 0.],
        [0., 0., 0.]])
tensor([[0.5000, 0.5000, 0.5000],
        [0.5000, 0.5000, 0.5000]])
tensor([[0.3333, 0.3333, 0.3333],
        [0.3333, 0.3333, 0.3333]])
```

Your output is exactly what that code should print.

---

## Corrections log

| What you said | What is right |
|---|---|
| `dim` shows how many dimensions the tensor has | That is `tensor.dim()`. `dim=` in softmax picks the walking direction. |
| softmax "squeezes numbers between 0 and 1" | True, but incomplete: the numbers in a GROUP also add to 1. |
| `dim=5` for shape (4, 2), rows to 1 | `dim=1`. `dim` counts directions in the shape, not rows plus columns. |
| `dim=1` for shape (3, 5), columns to 1 | `dim=0`. `dim` names the direction softmax walks. |
| Two possible `dim` values because "one row and one column" | Two values is right. The reason is the shape has two numbers; (3, 5) is 3 rows and 5 columns. |
| `5.000 + 5.000 = 1` | `0.5000 + 0.5000 = 1.0000`. Dropped decimals. |
| "add up the rows" for `dim=0` | `dim=0` makes columns the GROUPs. |
| side by side = "a column" | Side by side is a row. |
| `0.333 + 0.333 + 0.333 = 0.999` | `0.3333 x 3 = 0.9999`. Copy the real digits from the printout. |
| "A group is the way softmax walks along" | The walking is `dim`. The GROUP is the numbers softmax passes on that walk. |

---

## What you did well

- Labeled a guess honestly ("not a confident answer, rather a confident guess").
- Asked an engineer's question: "why `torch.zeros` and not `torch.tensor`?"
- Said "I had a hard time understanding it" instead of pretending. That is what fixed the explanation.
- Typed a real sum check with real digits (0.5000 + 0.5000 = 1).
- Applied the rounding-gap idea correctly on your own.

---

## Still open (carried to Day 153)

1. How many GROUPs are on the `dim=1` table, and what in the printout tells you?
2. Retype the sum of one `dim=1` GROUP using 0.3333 three times, and say what it displays vs 1.
3. Pin down row vs column. Hook given at the end: a **row** is like theater seats, people side by side; a **column** is like a pillar, blocks stacked on top of each other. Untested. If it does not stick, we switch to code you type.
4. Then the bank softmax code (`torch.softmax(raw, dim=0)`). It uses `dim=0` because a plain list has only one direction.

---

## Remaining count (you like this at stream end)

- **Transformer category:** 5 subcategories: paper (off-stream), self-attention + multi-head (we are here), positional encoding, encoder-decoder, modern improvements.
- **Left inside self-attention:** 4 steps: softmax code (`dim` understanding in progress), `Self_attention_one.py` + dot product, query/key/value, multi-head.

---

## Stream safety reminder

Your terminal prompt and every traceback show your Windows user-folder path. Decide before the next stream whether that is okay to show. No credentials were involved today.
