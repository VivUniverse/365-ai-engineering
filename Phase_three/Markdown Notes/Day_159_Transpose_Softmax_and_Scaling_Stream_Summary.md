# Day 159 Stream Summary: Transpose, the Attention Chain in Code, and Scaling

**Series:** AI Engineering for 365 Days (Day 159/365)
**Category:** Phase 3 → The Transformer Architecture → Self-Attention
**How it ended:** stopped tired after about 2 hours 50 minutes of streaming. An honest stop, not a skipped step.

---

## The big picture

On Day 158 you built a KEY table with `torch.stack`. Today the flip (transpose) turned that table into something list x matrix can use, and then you ran the whole attention chain for **word 1**, from embedding to NEW VALUE, in one file: `Chain_Practice_One.py`. You also met the scaling step.

The chain as it stands in your file:

```
embedding
  → x W_Q, W_K, W_V                     → QUERY, KEYs, VALUEs
  → torch.stack                         → key_table, value_table
  → q_1 @ key_table.T                   → RAW SCOREs
  → ÷ divisor                           → shrunk RAW SCOREs
  → softmax (e^, divide by the SUM)     → WEIGHTs
  → weights @ value_table               → NEW VALUE
```

---

## 1. Transpose (`.T`)

**The problem:** the QUERY has 2 numbers, but `key_table` has 3 ROWs of 2. List x matrix pairs the list with the **COLUMNs**, and `torch.stack` laid each KEY out as a ROW. So the multiplication crashes.

**The fix:** flip the table so every ROW stands up as a COLUMN. That flip is called a **transpose**, written `.T`.

- **By hand:** ROW 1 [7, 0, 2], ROW 2 [1, 6, 3] flipped to [7, 1], [0, 6], [2, 3]. Correct on the first try.
- **Shape slip:** you wrote both shapes reversed. I re-taught it with two counts and a worked example, and you then wrote it right:
  1. Count the **lines**. That is the ROWs.
  2. Count the numbers inside **one** line. That is the COLUMNs.
  - Original table: 2 ROWs and 3 COLUMNs. Flipped table: 3 ROWs and 2 COLUMNs.
- **In code:** you added `print(key_table.T)` and `print(key_table.T.shape)` to `Stack_Practice_One.py`, predicted first, and the real output matched your prediction: `[[6, 0, 4], [1, 5, 4]]` and `torch.Size([2, 3])`.

| Formal phrase | What it means on your table |
|---|---|
| Transpose | The flip you did by hand |
| swaps the rows and columns of a matrix | Each ROW stands up as a COLUMN |
| shape (m, n) becomes (n, m) | 3 ROWs x 2 COLUMNs becomes 2 ROWs x 3 COLUMNs |

---

## 2. RAW SCOREs for all words

You built `Chain_Practice_One.py` with the same matrices as `QKV_Practice_One.py` (written with `.0` so softmax can run) and three words.

| Item | Value |
|---|---|
| W_Q | [[2, 1], [0, 3]] |
| W_K | [[1, 0], [2, 1]] |
| W_V | [[3, 2], [1, 0]] |
| Embeddings e_1, e_2, e_3 | [1, 1], [2, 0], [0, 1] |
| q_1 = e_1 @ W_Q | [2, 4] |
| KEYs k_1, k_2, k_3 | [3, 1], [2, 0], [2, 1] |
| VALUEs v_1, v_2, v_3 | [4, 2], [6, 4], [1, 0] |
| `key_table` and `value_table` | both `torch.Size([3, 2])`: 3 words, 2 numbers per word |
| `raw_scores = q_1 @ key_table.T` | [10, 4, 8] |

You asked me to explain the math behind `[10, 4, 8]`, and it landed ("AHH, I see"). The walk-through, in short:

- `key_table.T` has the KEYs as COLUMNs: [3, 1], [2, 0], [2, 1].
- `q_1 = [2, 4]` takes a dot product with each COLUMN: 2x3 + 4x1 = **10**, 2x2 + 4x0 = **4**, 2x2 + 4x1 = **8**.
- One RAW SCORE per word. The 10 is word 1's QUERY matched against its own KEY.

| Formal phrase | In your file |
|---|---|
| the dot product of the query vector with every key vector | the three sums above |
| computed as a vector-matrix product with the transposed key matrix | `q_1 @ key_table.T` |
| yields one attention score per token | `raw_scores`, one RAW SCORE per word |

---

## 3. Softmax on the RAW SCOREs, and rounding

`weights = torch.softmax(raw_scores, dim=0)` gave **[0.8789, 0.0022, 0.1189]**, summing to 1.0.

- **Your prediction** divided each RAW SCORE by their total (10/22, 4/22, 8/22 = 0.4545, 0.1818, 0.3636). The division was right, but the e^ step was skipped, so it was a plain share of the total and not softmax. **Adding up to 1 is not proof of softmax**, because any share of a total adds to 1.
- **You ran the e^ step on the calculator** and got the method right: RAW SCORE → e^ → divide by the SUM → WEIGHT. The real e^ numbers are 22,026.47, 54.60, 2,980.96, with SUM 25,062.02.
- **Chopping vs rounding:** your check "0.87 + 0.0021 + 0.11 = 0.9821 = 1" came from chopped numbers. Rule: look at the first digit you are about to throw away. If it is 5 or more, bump the last kept digit up. If a sum check misses 1 by more than the last decimal, hunt for a chopped number.
- **Word 2's WEIGHT:** 54.60 ÷ 25,062.02 = 0.002178595..., which rounds to **0.0022** and matches your terminal.

---

## 4. WEIGHT x VALUE = NEW VALUE

`new_value = weights @ value_table`

You worked out the key point yourself: the matrix multiplication **multiplies each WEIGHT by its VALUE number (the CONTRIBUTIONs) and adds them up (the NEW VALUE)** in a single step. That is why one variable does the whole job.

| | Your hand answer | Terminal |
|---|---|---|
| First number | 3.6477 | 3.6475 |
| Second number | 1.7666 | 1.7665 |

The tiny gap is not an error. You multiplied with WEIGHTs rounded to 4 decimals, and torch keeps more digits. Same story as your Day 151 answer of 1.5328 against 1.5327.

Shape: `new_value.shape` is `torch.Size([2])`. A single list has just one number in its shape. (Your comment said 3, a typo.)

| Formal phrase | In your file |
|---|---|
| the attention output is a weighted sum of the value vectors | `weights @ value_table` |
| each token's value vector is scaled by its attention weight | WEIGHT x VALUE, the CONTRIBUTIONs |
| summed across tokens | the three-term sums, giving `new_value` |

---

## 5. All words asking (skipped by your choice)

Only word 1 has asked so far. For every word to ask, you stack the QUERYs into a `query_table` and run `query_table @ key_table.T`. You said you already know how to compute this and wanted to move on, and I agreed. You did **not** type or run those lines. What I told you:

- ROW 1 of the answer is word 1's RAW SCOREs (the [10, 4, 8] you already have), ROW 2 is word 2's, ROW 3 is word 3's.
- The answer is 3 ROWs and 3 COLUMNs, one RAW SCORE per asking word per word.
- Softmax on that table uses `dim=1`, because each ROW is one asker's GROUP.

---

## 6. Scaling: divide by the square root of the list length

**The problem:** a dot product adds one product per spot, so RAW SCOREs grow just because the lists are longer. Big RAW SCOREs go into e^, which turns gaps into huge ones, so softmax gets too sharp and one word hogs almost all the attention.

**The fix:** before softmax, divide every RAW SCORE by the square root of the list length (d_k).

EXAMPLE ONLY (not your numbers): RAW SCOREs [16, 8] with 64-number lists give WEIGHTs 0.9997 and 0.0003. Divide by 8 first, getting [2, 1], and the WEIGHTs become 0.73 and 0.27.

The chain with the new step in place:

**RAW SCORE → ÷ divisor → e^ → divide by the SUM → WEIGHT → x VALUE → NEW VALUE**

| Formal phrase | In your file |
|---|---|
| d_k, the key dimension | How many numbers sit inside one KEY (2 in your file) |
| scale by 1/√d_k | Divide every RAW SCORE by √(list length) |
| softmax(QKᵀ / √d_k) | The WEIGHTs, with the shrink placed before softmax |

**What you did:** you divided by 1.732 (the square root of 3) and got RAW SCOREs [5.7737, 2.3095, 4.6189], WEIGHTs [0.7427, 0.0232, 0.2341], and NEW VALUE [3.3443, 1.5784]. Your arithmetic was right and the softmax did get less sharp.

**The gap:** the 3 is the **word count**. The divisor needs the **list length**, which is the second number in `torch.Size([3, 2])`. The correct divisor is the square root of 2 = **1.4142**, and the first RAW SCORE becomes 10 ÷ 1.4142 = 7.0711.

**Your good question:** "Do we apply softmax first and then shrink?" No. Shrink first, then softmax. The e^ step is where the damage happens, and dividing afterwards cannot undo it. Softmax is also the step that guarantees the WEIGHTs add to 1, so anything done after it breaks that.

Because you were too tired to think by that point, I gave you the answer (√2 = 1.4142) plainly. You haven't made that edit or rerun it yet.

---

## Files touched today (Phase_three/Python_files)

| File | What it holds |
|---|---|
| `Stack_Practice_One.py` | Day 158 key_table, plus `.T` and `.T.shape` lines (typed, predicted, matched) |
| `Chain_Practice_One.py` | New today: Q/K/V for 3 words, tables, RAW SCOREs, softmax, `weights @ value_table`, and the scaling line with the **wrong divisor 1.732** |

**Stale comments to tidy when you feel like it:** the hand-math comments at the bottom of `Chain_Practice_One.py` show the WEIGHTs from the version without a divisor, and the first comment still says `q_1 = [2, 4] 2 Rows and 3 Columns` (a single list has no ROWs or COLUMNs).

---

## Where you stand

**Closed today:** transpose (by hand and in code), RAW SCOREs per word, softmax on the RAW SCOREs in code with the rounding rule, WEIGHT x VALUE = NEW VALUE, and the chain for word 1 end to end in one file.

**Still open from today:**
- The divisor count: swap `/ 1.732` for the square root of the list length (2), rerun, and be able to say which number in `torch.Size([3, 2])` counts the words and which is d_k.
- Optional and your call: the all-words `query_table` lines and softmax `dim=1`.

**Shaky, so keep an eye on it:** reading shapes as ROWs x COLUMNs (use the two counts), choosing the right count for d_k, the order shrink-then-softmax, rounding instead of chopping, and not skipping the e^ step.

---

## Remaining count

- **Self-Attention:** one small closure left (the divisor count above).
- **Then:** multi-head attention.
- **Then 4 more Transformer subcategories:** reading the paper (off-stream), positional encoding, encoder-decoder, and modern improvements.
- **Then:** the Dataset class gap-fill, and Project 3 (a basic transformer from scratch in PyTorch).

**Day 160 starts:** quick recap, close the divisor in the first few minutes, then multi-head while you are fresh.

---

## Standing reminders

- **Copyright-free only:** everything on stream stays copyright-free or hand-made. Nothing from the 2017 paper (figures, text, PDF) goes on screen.
- **Stream safety:** your terminal prompt and tracebacks show your Windows user-folder path. Flag anything private before it appears on screen.
