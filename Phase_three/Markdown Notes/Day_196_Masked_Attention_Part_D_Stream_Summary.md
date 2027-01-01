# Day 196: Masked Attention in Code (Stream Summary)

**Series:** AI Engineering for 365 Days
**Path:** Phase 3 → Project 3 (generate) → Step 4 (one block in code) → Part D (masked attention in code)
**Result:** PART D CLOSED. Project 3 count: 7 steps, 3 closed, 4 remaining. Step 4 has 5 parts: A, B, C, D closed; only E remaining.

---

## 1. Recap at the open (numbers on screen)

- Causal mask [a block that hides the words after the current one]: `[[1,0,0],[1,1,0],[1,1,1]]`.
- `hide = mask == 0` gives a True/False grid where True = HIDE.
- `masked_fill(hide, float('-inf'))` turned `[1.5, 4.0, 2.5]` into `[1.5, -inf, -inf]`, and `softmax(dim=-1)` gave `[1, 0, 0]`.
- Mask BEFORE softmax: `[3, 1, -inf]` gives `[0.8808, 0.1192, 0]`, which adds to 1.

The attention chain with the mask in its place (first word, d_k = 2, VALUEs `[4,2]`, `[6,4]`, `[1,0]`):

| Step | Numbers |
|------|---------|
| RAW SCORES [the match numbers] | `[10, 4, 8]` |
| Divide by sqrt(d_k) = 1.4142 | `[7.0711, 2.8284, 5.6569]` |
| MASK (word 1 may only look at itself) | `[7.0711, -inf, -inf]` |
| softmax → WEIGHTS | `[1, 0, 0]` |
| WEIGHTS x VALUE | `[4, 2]` (unmasked it was `[3.4429, 1.6362]`) |

---

## 2. New syntax taught: `** 0.5` (square root)

Asked first whether he had seen it: "I have not." Taught on a small example.

| Code | Result | Check |
|------|--------|-------|
| `8 ** 2` | `64` | 8 × 8 |
| `64 ** 0.5` | `8.0` | 8.0 × 8.0 = 64 |
| `2 ** 0.5` | `1.4142` | 1.4142 × 1.4142 = 2.0000 |

- `x ** 0.5` = the square root of x (the number that, multiplied by itself, gives x). It always prints as a decimal.
- His check: `121 ** 0.5` = **11**, verified by 11 × 11 = 121 (calculator screenshot). CORRECT.
- Free notes: Python prints `11.0`, not `11`. The calculator's `^` is NOT a power in Python; in code always type `**`.
- Reappears: `d_k ** 0.5` in every attention block, including the class in Part E.

---

## 3. The file: `Masked_Attention_Step4.py` (typed by him, output exact)

```python
import torch

q = torch.tensor([[2.0, 1.0], [1.0, 3.0], [0.0, 2.0]])
k = torch.tensor([[1.0, 2.0], [3.0, 0.0], [1.0, 1.0]])
v = torch.tensor([[5.0, 1.0], [2.0, 6.0], [4.0, 3.0]])

d_k = 2

raw = q @ k.T # We transpose because we need middle number to match: [3, 2] [3,2] = Crash. [3, 2] [2, 3] = Work.

scaled = raw / (d_k ** 0.5) # raw / sqrt of d_k

mask = torch.tril(torch.ones([3, 3]))
hide = mask == 0
masked = scaled.masked_fill(hide, float('-inf'))

weights = torch.softmax(masked, dim=-1)
result = weights @ v

print("raw:", raw)
print("scaled:", scaled)
print("masked:", masked)
print("weights:", weights)
print("result:", result)
print("result shape:", result.shape)
```

His real output:

```
raw: tensor([[4., 6., 3.],
        [7., 3., 4.],
        [4., 0., 2.]])
scaled: tensor([[2.8284, 4.2426, 2.1213],
        [4.9497, 2.1213, 2.8284],
        [2.8284, 0.0000, 1.4142]])
masked: tensor([[2.8284,   -inf,   -inf],
        [4.9497, 2.1213,   -inf],
        [2.8284, 0.0000, 1.4142]])
weights: tensor([[1.0000, 0.0000, 0.0000],
        [0.9442, 0.0558, 0.0000],
        [0.7679, 0.0454, 0.1867]])
result: tensor([[5.0000, 1.0000],
        [4.8326, 1.2790],
        [4.6771, 1.6003]])
result shape: torch.Size([3, 2])
```

His comment on the `.T` line states the @ TEST correctly. He used `torch.ones([3, 3])`, which works exactly like `torch.ones(3, 3)`.

---

## 4. The program in order (following ONE word's line, word 1)

Each line's OUT is the next line's IN. Lines 3 and 4 were already his from Part C.

| Order | Line | Word 1's line after it |
|---|---|---|
| 1 | `raw = q @ k.T` | `[7, 3, 4]` |
| 2 | `scaled = raw / (d_k ** 0.5)` | `[4.9497, 2.1213, 2.8284]` |
| 3 | `mask`, `hide`, `masked` | `[4.9497, 2.1213, -inf]` |
| 4 | `weights = torch.softmax(masked, dim=-1)` | `[0.9442, 0.0558, 0]` |
| 5 | `result = weights @ v` | `[4.8326, 1.2790]` |

**Line 1: why `.T`.** `q` is `[3, 2]` and `k` is `[3, 2]`. `q @ k` would be `[3,2] @ [3,2]`, and the middle numbers 2 and 3 don't match, so it crashes. `k.T` swaps lines and columns to `[2, 3]`. Now it is `[3,2] @ [2,3]`, the middle 2 and 2 match, and the answer is `[3, 3]`. In `raw`, the LINE is the word asking and the COLUMN is the word being looked at, the same layout as the mask grid.

Word 1's QUERY `[1, 3]` matched against each KEY:

| Matched against | Math | Match number |
|---|---|---|
| `k[0] = [1, 2]` | 1×1 + 3×2 = 1 + 6 | 7 |
| `k[1] = [3, 0]` | 1×3 + 3×0 = 3 + 0 | 3 |
| `k[2] = [1, 1]` | 1×1 + 3×1 = 1 + 3 | 4 |

**Line 2: scaling.** `d_k ** 0.5` = `2 ** 0.5` = 1.4142. `/` divides every spot of `raw` by that one number: 7 / 1.4142 = 4.9497, 3 / 1.4142 = 2.1213, 4 / 1.4142 = 2.8284.

**Line 5: `weights @ v`** for word 1 (shapes `[3,3] @ [3,2]`, middle 3 and 3 match, answer `[3, 2]`):

| Share | × VALUE line | Result |
|---|---|---|
| 0.9442 | × `[5, 1]` | `[4.7210, 0.9442]` |
| 0.0558 | × `[2, 6]` | `[0.1116, 0.3348]` |
| 0 | × `[4, 3]` | `[0, 0]` |
| **Add them** | | **`[4.8326, 1.2790]`** |

The mask lines for word 1: `mask` line 1 = `[1, 1, 0]`; `hide` line 1 = `[False, False, True]`; `masked` line 1 = `[4.9497, 2.1213, -inf]`.

---

## 5. His real output checked against hand math

| Check | Hand math | His output |
|---|---|---|
| `raw` line 2 | 0×1 + 2×2 = 4, 0×3 + 2×0 = 0, 0×1 + 2×1 = 2 | `[4., 0., 2.]` ✓ |
| `scaled[2,2]` | 2 / 1.4142 = 1.4142 | `1.4142` ✓ |
| `masked` line 2 | last word, nothing hidden | no `-inf` ✓ |
| `weights` line 2 | e^ `[16.918, 1, 4.1132]`, SUM 22.031 | `[0.7679, 0.0454, 0.1867]` ✓ |
| `result` line 2 | 0.7679×`[5,1]` + 0.0454×`[2,6]` + 0.1867×`[4,3]` | `[4.6771, 1.6003]` ✓ |

Free note: hand math gives 1.6004 for the last spot because it used shares rounded to 4 decimals; PyTorch keeps more digits.

---

## 6. Side questions (both from him / chat)

**Chat: "what is a basic transformer?"** A model that reads or writes text by letting every word LOOK at other words and take a weighted mix of what they hand over (attention). It is a stack of identical blocks. Project 3 is the "writer" version: it sees the words written so far and guesses the next one.

| Piece | Job | Project 3 |
|---|---|---|
| Embedding + position list | each word's number → a line of numbers + its spot | Step 3, CLOSED |
| Masked attention | each word mixes the VALUEs of earlier words only | Step 4 Part D, CLOSED today |
| Add & norm + feed-forward | keep the word, add a correction, tidy the numbers | Step 4 Parts A and B, CLOSED |
| Stack of blocks | repeat the block | Step 5 |
| Output layer | score every word in the vocabulary as the next word | Step 5 |

**His question: what is d_k?** d_k = how many numbers sit in ONE word's KEY line (the QUERY line has the same count). In his file `q` is `[3, 2]`: 3 words (the number of lines, NOT d_k), 2 numbers per line, so d_k = 2.

| What | Value |
|---|---|
| Word 0's QUERY and KEY | `[2, 1]` and `[1, 2]` |
| Match number | 2×1 + 1×2 = 4 = `raw[0,0]` |
| After dividing by sqrt(d_k) | 4 / 1.4142 = 2.8284 = `scaled[0,0]` |

Why it matters: each match number adds d_k products, so bigger d_k gives bigger numbers and a spikier softmax: `[2, 0]` → `[0.8808, 0.1192]`, but `[8, 0]` → `[0.9997, 0.0003]`. Dividing by sqrt(d_k) keeps the numbers calm. With several heads, d_k = d_model / h.

| Formal phrasing | Mapped word by word |
|---|---|
| "d_k is the dimensionality of the key vectors." | **dimensionality** = how many numbers; **key vectors** = each word's KEY line |

---

## 7. Own-words check (after the file)

**Part 1: why does line 0 of `weights` get ALL the share?**
His answer: the writer has no idea what comes after the current word. The logic is TRUE but stops one step early: it explains why the mask hides the words, not why line 0 gets all the share. Label note: "numbers after" should be "words after".

The SUM mechanism (line 0):

| Step | Line 0 |
|---|---|
| `masked` | `[2.8284, -inf, -inf]` |
| e^ each spot | `[16.918, 0, 0]` |
| SUM | 16.918 + 0 + 0 = 16.918 |
| Each e^ ÷ SUM | `[1, 0, 0]` |

The hidden spots became exactly 0 BEFORE the SUM was made, so only line 0's own number is left, and it divides by itself.

**Part 2 (he turned it into a question): why multiply `weights @ v`?** The WEIGHTS say how much to take from each word; the VALUEs are what you take. Each VALUE line times its share, added, gives the NEW VALUE line.

| Word | `weights` line | `result` line |
|---|---|---|
| 0 | `[1, 0, 0]` → copies its own VALUE | `[5, 1]` (exactly `v` line 0) |
| 1 | `[0.9442, 0.0558, 0]` → mostly `[5,1]`, a little `[2,6]`, none of `[4,3]` | `[4.8326, 1.2790]` |
| 2 | `[0.7679, 0.0454, 0.1867]` → a mix of all three | `[4.6771, 1.6003]` |

---

## 8. Reusable TESTS from today

- **One visible spot:** if a line has only ONE visible spot, its e^ number is the whole SUM, so its share is 1.
- **Result line:** a `result` line is each WEIGHT times the SAME-numbered VALUE line, added. A weights line of 1 and zeros means "copy that one VALUE line".
- **@ TEST:** the two numbers touching in the middle must match; the answer is the outer numbers. `[3,2] @ [3,2]` crashes; `[3,2] @ [2,3]` → `[3,3]`; `[3,3] @ [3,2]` → `[3,2]`.
- **Chain order:** RAW SCORE → divide by sqrt(d_k) → MASK → softmax → x VALUE. The mask goes AFTER the scaling and BEFORE the softmax.

| Formal phrasing | Mapped word by word |
|---|---|
| "Masked scaled dot-product attention: the scores are scaled, future positions are set to negative infinity, and a softmax turns each row into weights." | **scaled** = divided by sqrt(d_k); **future positions** = the True spots of `hide`; **negative infinity** = `float('-inf')`; **each row into weights** = `dim=-1`, every line adds to 1 |
| "The output is a weighted sum of the value vectors." | **weighted** = each VALUE line times its share; **sum** = add them; **value vectors** = the lines of `v` |

---

## 9. Count and what is next

| # | Step | Status |
|---|------|--------|
| 4 | One block in code | Parts A, B, C, D CLOSED; Part E remaining |
| 5 | Stack the blocks + output layer | not started |
| 6 | Training loop | not started |
| 7 | Generate text one word at a time | not started |

**Project 3: 7 steps, 3 closed, 4 remaining** (Step 4 is in progress, 1 part left).

**Next stream (Day 197):** Part E, the Block as an `nn.Module` class (holds nn.Linear, nn.ReLU(), nn.LayerNorm objects). Earlier work that reappears: classes and `__init__`, feed-forward, residual, layer norm, masked attention.

**Pending:**
- Asked "have you seen `nn.Module` before?": NOT answered (tired stop). Re-post fresh next stream.
- Own-words cold checks still waiting on NEW numbers (softmax dim on a new shape, why -inf makes a share 0, nn.Linear, broadcasting, and the others listed in the transfer prompt).
