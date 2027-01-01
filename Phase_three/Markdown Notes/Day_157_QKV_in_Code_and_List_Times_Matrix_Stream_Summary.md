# Day 157 — Query / Key / Value in Code and List × Matrix (Stream Summary)

**Series:** AI Engineering for 365 Days | **Day:** 157 / 365
**Category:** Phase 3 → The Transformer Architecture → Self-Attention → step 2 (Query / Key / Value)
**How it ended:** stopped tired, by request. Next stream: Day 158.

---

## What got CLOSED today

- ROW vs COLUMN under softmax `dim` (re-check passed)
- List × matrix by hand (re-taught after a repeat slip, then correct twice)
- `torch.matmul` and `@` (predicted, typed, run, output matched)
- Q/K/V in code: one embedding through three matrices, typed and run (`QKV_Practice_One.py`)
- Why the same embedding gives three different lists (three different matrices)

---

## 1. Opening and warm-up

- Trigger phrase given exactly, stream-safety flag first (terminal prompt and tracebacks show the Windows user-folder path, his call whether it is public).
- One-breath recap: `dim` picks the GROUP; dot product = multiply matching spots, add up = RAW SCORE; the chain RAW SCORE → e^ → divide by the SUM → WEIGHT → × VALUE → CONTRIBUTION → sum = NEW VALUE; QUERY asks, KEY is matched, VALUE is handed over; list × matrix = dot product with each COLUMN.
- ROW/COLUMN check on the table `[[2, 7, 1], [5, 3, 9]]`: `dim=0` → GROUPs are COLUMNs; `dim=1` → GROUPs are ROWs. **Right.**
  - dim=0 GROUPs: [2, 5], [7, 3], [1, 9]. dim=1 GROUPs: [2, 7, 1], [5, 3, 9].

---

## 2. List × matrix by hand

### What went wrong first
- In his own words he described pairing `list[0] * matrix[0]` and so on. `matrix[0]` is the top ROW, so the list was meeting a ROW instead of a COLUMN (the same slip as Day 156).
- On list `[2, 5]` with matrix ROWs `[4, 1]` and `[3, 6]`:
  - first answer: all four products added into one number (49)
  - second answer: paired 2 with 4 and 5 with 1, which sit side by side in the top ROW (13)
- A pointer in words failed twice.

### His call (a good one)
He said that repeating the same mistake means the method did not land, and asked for it to be taught again, **fully worked, before being asked a question.** That fixed it.

### The re-teach: school grades
A student has homework 70 and exam 90, so the list is `[70, 90]`. Two grading recipes, stored as stacked groups:

| | scheme A | scheme B |
|---|---|---|
| homework weight | 0.5 | 0.2 |
| exam weight | 0.5 | 0.8 |

- Scheme A (first COLUMN): 70 × 0.5 = 35, 90 × 0.5 = 45, total **80**
- Scheme B (second COLUMN): 70 × 0.2 = 14, 90 × 0.8 = 72, total **86**
- Answer: `[80, 86]`, one number per COLUMN

Rules that fall out of it:
- The number of ROWs in the matrix equals the length of the list (each list number needs its own slot in every recipe).
- The number of COLUMNs equals the length of the answer (each COLUMN is one recipe and gives one number).
- A ROW is the wrong group to pair with: it mixes numbers from different recipes. A COLUMN is one recipe.

### His redo (correct)
List `[2, 5]`, ROWs `[4, 1]` and `[3, 6]`:
- COLUMNs (stacked): `[4, 3]` and `[1, 6]`
- first number: 2 × 4 = 8, 5 × 3 = 15, total **23**
- second number: 2 × 1 = 2, 5 × 6 = 30, total **32**
- answer **[23, 32]**
- Typing slip only: he wrote "6 + 30" for the second sum, and the 32 was right.

### Formal phrasing, mapped onto what was just done

| Formal phrase | In our example |
|---|---|
| "the vector" | the list `[70, 90]` |
| "multiplied by a matrix" | the table of recipes |
| "each output entry is the dot product" | each grade = multiply the matching spots, then add |
| "of the vector with one column" | pair the list with ONE recipe, the stacked group |

---

## 3. `torch.matmul` and `@` — `Matrix_Refresher_Two.py`

He said he had used `torch.matmul` before and only needed the syntax refresher.

```python
import torch

x = torch.tensor([2, 5])
m = torch.tensor([[4, 1], [3, 6]])

print("Result: ", torch.matmul(x, m))
print("Result with @: ", x @ m)


y = torch.tensor([5, 2])
w = torch.tensor([[3, 0, 2], [1, 5, 3]])

print("Result: ", torch.matmul(y, w))
print("Result with @: ", y @ w)
```

- Predictions (written before running): `[23, 32]` and `[17, 10, 16]`, both correct, including the new 2 ROWs × 3 COLUMNs shape.
- Real output: `tensor([23, 32])` twice, `tensor([17, 10, 16])` twice. Matched.
- Why the second answer has 3 entries: three COLUMNs, and each COLUMN gives one number of the answer (each COLUMN is one recipe).
- `torch.matmul(a, b)` and `a @ b` are the same operation; `@` is the common one in transformers.

---

## 4. Q/K/V in code — `QKV_Practice_One.py`

```python
import torch

e = torch.tensor([1, 4])

W_Q = torch.tensor([[2, 1], [0, 3]])
W_K = torch.tensor([[1, 0], [2, 1]])
W_V = torch.tensor([[3, 2], [1, 0]])

query = e @ W_Q
key = e @ W_K
value = e @ W_V

print(f"Query: {query}")
print(f"Key: {key}")
print(f"Value: {value}")
```

- Hand-work for the QUERY: he pulled out W_Q's COLUMNs himself (2 over 0, and 1 over 3), then 2 × 1 = 2 and 4 × 0 = 0 → 2; 1 × 1 = 1 and 4 × 3 = 12 → 13. **QUERY [2, 13], right, with no pointer.**
- He chose not to compute KEY and VALUE by hand to save time; the logic was already proven on the QUERY, so the step was closed. Checked by hand afterward: KEY [9, 4], VALUE [7, 2].
- Real output:
  - `Query: tensor([ 2, 13])`
  - `Key: tensor([9, 4])`
  - `Value: tensor([7, 2])`
- Why three different lists from the same `e`: because `e` was multiplied with three different matrices. The difference is the numbers inside the matrices (the recipes).
- Tie-back: those MATRIX NUMBERS are what the optimizer nudges, so W_Q drifts toward recipes that make good QUERYs, W_K toward good KEYs, W_V toward good VALUEs. The attention WEIGHT is stored in none of them; it is recomputed from QUERY and KEY on every pass.

---

## Slips and free notes (so they don't resurface)

- Pairing the list's numbers with a ROW instead of a COLUMN: repeated three times in words today, then clean twice after the worked example. Re-check once with new numbers next stream.
- Adding all four products into one number: each COLUMN produces ONE number of the answer.
- One typing slip: "6 + 30" instead of "2 + 30" (answer was right).
- Label note: say "COLUMNs (each one is a recipe)" rather than "groups of columns".

---

## Vocabulary (kept stable)

- **QUERY:** the list a word uses to ASK. **KEY:** the list a word wears so others can MATCH. **VALUE:** the list a word HANDS OVER once matched.
- **MATRIX NUMBERS:** the numbers stored inside W_Q, W_K, W_V (the optimizer nudges them). The attention **WEIGHT** is computed, never stored.
- **ROW** = side by side (theater row). **COLUMN** = stacked (pillar). A COLUMN of the matrix is one recipe.
- **RAW SCORE** (dot product) → e^ numbers → divide by the SUM of the e^ numbers → **WEIGHT** → × **VALUE** = **CONTRIBUTION** → sum = **NEW VALUE**.

---

## Files created today (`Phase_three/Python_files`)

- `Matrix_Refresher_Two.py` — `torch.matmul` and `@` on `[2, 5]` and `[5, 2]`
- `QKV_Practice_One.py` — one embedding through W_Q, W_K, W_V

---

## Not done today, coming next

1. Re-check list × matrix once with NEW numbers (pair the list with a COLUMN).
2. `torch.stack`: the question "have you worked with it before, or from scratch?" was left unanswered. It fills the hole that one word's QUERY, KEY and VALUE are loose lists, but the chain needs every word's KEY in one table.
3. The full attention chain for ALL words in one file: QUERY dotted with each KEY, softmax, × VALUEs, sum.
4. Multi-head attention, introduced by the hole it fills.
5. Optional (his call): own-words restatement of the full chain, and the parked Day 146–149 items.

**Remaining count:** self-attention has 2 pieces left (the full chain in code with `torch.stack`, then multi-head). After those, 4 more Transformer subcategories: paper (off-stream), positional encoding, encoder-decoder, modern improvements (Flash Attention, KV caching, MoE). Then Project 3.

---

## Copyright note

Everything used today was hand-invented (toy lists, small matrices, the school-grades example). Nothing was copied from a dataset, paper or other source.
