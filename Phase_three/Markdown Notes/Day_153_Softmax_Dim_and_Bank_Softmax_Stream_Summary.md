# Day 153: Softmax `dim` CLOSED + Bank Softmax in Code

**Series:** AI Engineering for 365 Days | **Category:** Phase 3 → The Transformer Architecture → Self-Attention
**Stopped:** honest stop (tired). Not a skip.

---

## 1. Stream at a glance

| Step | What happened | Result |
|---|---|---|
| Stream-safety flag | Terminal prompt and tracebacks show the Windows user-folder path (OneDrive Desktop). His call whether it is public. | Flagged at start |
| Recap | softmax = RAW SCORES to WEIGHTs that add to 1; `dim` = which numbers form a GROUP | Done |
| GROUP / ROW / COLUMN | Defined BEFORE asking | Zero label swaps all stream |
| GROUP test on 2x3 zeros printouts | Applied the test to ROWs and COLUMNs under `dim=0` and `dim=1` | All correct |
| 4x5 zeros prediction | Typed prediction, sent code unrun, then ran it | Output matched |
| Bank softmax in code | Typed `Bank_softmax_practice.py`, predicted, ran it | Output matched |
| Pacing | He asked not to be nitpicky about every sub-answer; agreed | Honored |
| Next step opened | Dot product (where RAW SCORES come from) | Question posed, not answered (tired) |

---

## 2. Labels defined this stream

- **GROUP** = a set of numbers that get added together to make 1.
- **ROW** = numbers *side by side* (a theater row).
- **COLUMN** = numbers *stacked* top to bottom (a pillar).

**The `dim` rule you proved with your own printouts:**
- `dim=0` walks top to bottom, so the GROUP is the stacked numbers, a **COLUMN**.
- `dim=1` walks left to right, so the GROUP is the side-by-side numbers, a **ROW**.

---

## 3. The GROUP test on the 2x3 zeros table

The test: *a GROUP is a set of numbers that adds to 1.*

**`dim=1` printout (all 0.3333):**
- A ROW: 0.3333 + 0.3333 + 0.3333 = 0.9999, about 1. The true sum is exactly 1. The 0.9999 is a **display gap**: only 4 decimals are shown, and the real number is 1/3.
- Count: **2 GROUPs (the 2 ROWs), 3 numbers each.**
- First COLUMN: 0.3333 + 0.3333 = 0.6666 (true 2/3). It **fails** the test, so it is not a GROUP.

**`dim=0` printout (all 0.5000):**
- First COLUMN: 0.5000 + 0.5000 = 1. **Passes.**
- First ROW: 0.5000 + 0.5000 + 0.5000 = 1.5000. **Fails.**
- Count: **3 GROUPs (the 3 COLUMNs), 2 numbers each.**

---

## 4. 4x5 zeros prediction (`torch.zeros(4, 5)`)

Code (typed and sent unrun, then run):

```python
import torch

table = torch.zeros(4, 5)

print(table)
print(torch.softmax(table, dim=0))
print(torch.softmax(table, dim=1))
```

**Your first prediction:** labels right (`dim=0` COLUMN, `dim=1` ROW), but the **counts were swapped** (4 GROUPs of 5 for `dim=0`, 5 GROUPs of 4 for `dim=1`). You also answered with "rows"/"columns" instead of labeling by `dim`.

**Corrected after tracing it back to the 2x3 proof:**
- `dim=0` = **5 GROUPs, 4 numbers in each** → each number = 1/4 = **0.2500**
- `dim=1` = **4 GROUPs, 5 numbers in each** → each number = 1/5 = **0.2000**

**Real output (matched):**

```
tensor([[0., 0., 0., 0., 0.],
        [0., 0., 0., 0., 0.],
        [0., 0., 0., 0., 0.],
        [0., 0., 0., 0., 0.]])
tensor([[0.2500, 0.2500, 0.2500, 0.2500, 0.2500], ...])   # dim=0
tensor([[0.2000, 0.2000, 0.2000, 0.2000, 0.2000], ...])   # dim=1
```

**Key method you used:** when all scores tie, every number in a GROUP = 1 ÷ (how many numbers are in that GROUP).

---

## 5. Plain list: why only `dim=0`

- A table `(4, 5)` has two numbers in its shape, so two directions: `dim=0` or `dim=1`.
- A plain list of 3 numbers has shape `(3,)`: one number in the shape, so **one direction**. Only `dim=0` exists. The whole list is ONE GROUP of 3.
- (`dim=1` on it would raise "Dimension out of range". Not run yet.)
- You had used `torch.softmax` only on tables before this; the plain list was new.

---

## 6. Bank softmax in code (`Bank_softmax_practice.py`, typed and run)

```python
import torch

raw = torch.tensor([6.0, 4.0, 2.0])
values = torch.tensor([1.0, 5.0, 5.0])

weights = torch.softmax(raw, dim=0)
print(weights)
print(weights.sum())

contributions = weights * values
print(contributions)
print(contributions.sum())
```

- `raw` = RAW SCORES (river 6, sat 4, watched 2)
- `values` = VALUEs (river 1.0, sat 5.0, watched 5.0)
- `weights * values` multiplies matching positions = your hand CONTRIBUTION step (WEIGHT x VALUE per word)

**Your written predictions:**
1. `weights.sum()` = 1.0 because the WEIGHTs 0.8668, 0.1173, 0.0159 add to 1 (recalled from memory, tied to `dim=0`).
2. `contributions.sum()` = 1.5327, from contributions 0.8668, 0.5866, 0.0794.

**Real output (matched your prediction exactly):**

```
tensor([0.8668, 0.1173, 0.0159])
tensor(1.0000)
tensor([0.8668, 0.5866, 0.0794])
tensor(1.5327)
```

**The rounding lesson (you explained it correctly):**
- Day 151 by hand: you multiplied WEIGHTs you had **already rounded** to 4 decimals → contributions 0.8668, 0.5865, 0.0795 → NEW VALUE **1.5328**.
- `torch` keeps the full digits internally and rounds only when it prints → **1.5327**, the more accurate number.
- Same family as 0.3333 x 3 = 0.9999 and 2.718 vs e.

---

## 7. What worked / what to watch

**Worked:**
- Definitions first (GROUP, ROW, COLUMN), then questions: zero ROW/COLUMN swaps, the shakiest spot from Day 152.
- Copying digits exactly as printed (no dropped decimals this time).
- Predict-in-writing, send code unrun, then run, then compare.
- Applying the GROUP test instead of guessing.
- Tracing a slip back to your own proof (the 2x3 table) and fixing it.

**Slips (all fixed on the spot):**
- GROUP count vs GROUP size swapped on the 4x5 table.
- Labeling by "rows/columns" instead of by `dim`.
- First answer on the groups was vague ("the numbers that softmax ran across were the groups").
- Predicted contributions differed from hand numbers (0.5866 vs 0.5865, 0.0794 vs 0.0795) until you said why.

---

## 8. Pacing agreement

You asked not to be nitpicky about answering every part of a question when it is clear you know it, because of the 365-day pace. Agreed: no re-posing a skipped sub-question when your other answers show you know it. Wrong logic, syntax, and data still get corrected. Speed comes from fewer re-poses, not fewer checks.

---

## 9. Files from this stream (`Phase_three/Python_files`)

- `Softmax_dim_practice.py`: edited to `torch.zeros(4, 5)`, run, matched.
- `Bank_softmax_practice.py`: new, typed and run, matched.

All numbers were hand-invented toy examples. Copyright-free rule honored.

---

## 10. Status and what's next

**CLOSED today:** the softmax `dim` step.

**Self-Attention sub-category: NOT done. 3 steps left:**
1. Where RAW SCORES come from: the dot product in code (**you were asked what you know about the dot product and whether you've run `torch.dot`; unanswered because you stopped**)
2. Query / key / value
3. Multi-head attention

**Transformer category: 5 subcategories** (paper, off-stream; self-attention + multi-head, in progress; positional encoding; encoder-decoder; modern improvements).

**Carry-over:** `Self_attention_one.py` (Day 147): confirm it is typed and run, then explain `torch.dot(bank, river)` in your own words.

**Also coming:** one own-words version of the whole softmax chain (6 → 403.43 → divide by 465.42 → 0.8668) after the chain is built.

Phase 3 estimate: finish around Day 160-175 (an estimate, not a promise).

---

**Next is Day 154. Rest up. You went from swapped labels to zero swaps in one stream, and that is how this gets built.**
