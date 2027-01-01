# Day 161 — Multi-Head Attention: Matrix Shape Per Head + Joining the Heads (Stream Summary)

**Category:** Phase 3 → The Transformer Architecture → Multi-Head Attention (resumed from Day 160)
**Stream-safety:** terminal-path flag given at the start. No credentials, tokens or `.env` content involved.
**Copyright rule:** every number today was hand-invented toy data. Nothing from the 2017 paper was shown.
**Ended:** stopped tired by request, before typing `Cat_Practice_One.py`.

---

## 1. Recap used at the start

- Chain: RAW SCORE → divide by sqrt(d_k) → e^ → divide by the SUM → WEIGHT → x VALUE → NEW VALUE
- d_k = how many numbers sit inside ONE KEY
- ONE reading blurs everything into the same spots (trophy/big → [4.5, 4.5]); several heads side by side keep each piece
- Each head has its own W_Q, W_K, W_V
- Head size: d_k = d_model / h, so 6 / 3 = 2, and three heads of 2 side by side make 6 again

Earlier work reused today: LIST x MATRIX (Days 157-158), three matrices making QUERY/KEY/VALUE (Day 157), d_k (Day 160), `torch.stack` (Day 158, for contrast).

---

## 2. The big idea today: the shape of ONE head's W_Q

**The recipe rule:** in a list x matrix, each COLUMN is one RECIPE and gives ONE number of the answer. A recipe needs one matching spot (partner) for every number in the incoming list.

| count | what it equals |
|---|---|
| ROWs | numbers coming **IN** |
| COLUMNs | numbers going **OUT** |

**For one head with d_model = 6 and d_k = 2:** W_Q is **6 ROWs x 2 COLUMNs**. W_K and W_V are the same shape, for the same reason.

### How it was closed (3 rounds)

| round | his answer | verdict | what it showed |
|---|---|---|---|
| 1 | 3 rows, 2 columns ("the larger list was broken down into smaller lists") | COLUMNs right, ROWs wrong | the 3 came from the head count h; the breaking-down happens on the way OUT, not IN |
| 2 | 3 rows, 2 columns (reason: 3 x 2 = 6) | COLUMNs right, ROWs wrong again | treated 6 as the matrix size; 6 is the length of the incoming list and IS the ROW count |
| 3 | 6 rows, 2 columns (6 numbers come in, 2 go out) | **RIGHT, right reason** | ROWs = IN, COLUMNs = OUT |

Round 1 → he said "I did not understand", so the idea was rebuilt smaller with no question.
Round 2 was a repeat of the same slip → full worked re-teach with no question inside it (his Day 157 rule), then re-posed.

### Worked examples used (EXAMPLE ONLY numbers)

**Example A: 2 numbers in, 3 out.** List [6, 2].

| recipe | partners | products | answer number |
|---|---|---|---|
| 1 | 1, 4 | 6 + 8 | 14 |
| 2 | 3, 0 | 18 + 0 | 18 |
| 3 | 2, 5 | 12 + 10 | 22 |

Matrix `[[1, 3, 2], [4, 0, 5]]` = **2 ROWs x 3 COLUMNs**. Answer [14, 18, 22].
A matrix with only ONE ROW would leave the 2 with no partner, so every recipe needs one partner spot per incoming number.

**Example B: 4 numbers in, 2 out.** List [4, 1, 3, 2].

| recipe | partners | products | sum |
|---|---|---|---|
| 1 | 1, 0, 2, 1 | 4 + 0 + 6 + 2 | 12 |
| 2 | 2, 3, 0, 1 | 8 + 3 + 0 + 2 | 13 |

Matrix `[[1, 2], [0, 3], [2, 0], [1, 1]]` = **4 ROWs x 2 COLUMNs**. Answer [12, 13].
Key point: 4 x 2 = 8 stored numbers, not 4. ROWs x COLUMNs never has to equal the list length.

### Formal phrasing, mapped onto what he worked out

| formal phrase | plain meaning here | his numbers |
|---|---|---|
| shape of W_Q is (d_model, d_k) | ROWs x COLUMNs | 6 x 2 |
| d_model | numbers coming IN to the head | 6 (ROWs) |
| d_k | numbers going OUT of the head | 2 (COLUMNs) |
| d_k = d_model / h | head size from 6 numbers split across 3 heads | 6 / 3 = 2 |

Free note: `[6, 2]` is how a shape prints, as `torch.Size([6, 2])`. It is a shape, not a list.

---

## 3. Next idea started: joining the heads' answers with `torch.cat`

**The problem (shown first, with numbers).** Three heads each hand back a NEW VALUE of 2 numbers:

- head 1: [4, 7]
- head 2: [6, 3]
- head 3: [2, 9]

The next layer expects ONE list of 6 per word: **[4, 7, 6, 3, 2, 9]**. `torch.stack` would give a 3 ROWs x 2 COLUMNs table instead, which is not one list of 6.

**The tool:** `torch.cat` ("concatenate" = join end to end). Stack = piling three strips of paper on top of each other. Cat = taping them end to end into one long strip.

He said he had never seen it and asked for it from scratch (zero-assumption check done).

**Practice file assigned (NOT yet typed or run):** `Phase_three/Python_files/Cat_Practice_One.py`

```python
import torch

head_1 = torch.tensor([4, 7])
head_2 = torch.tensor([6, 3])
head_3 = torch.tensor([2, 9])

stacked = torch.stack([head_1, head_2, head_3])
joined = torch.cat([head_1, head_2, head_3])

print(stacked)
print(stacked.shape)
print(joined)
print(joined.shape)
```

Pending before running: one written line predicting what `joined` and `joined.shape` will show. Then run it and send code + real output.

---

## 4. Known cold after today

- Recipe rule for matrix shape: ROWs = numbers IN, COLUMNs = numbers OUT (closed on the third round; one cold check recommended on a NEW number pair)
- Per-head W_Q, W_K, W_V are each (d_model, d_k) = 6 x 2
- Why each head has its own three matrices; head size d_k = d_model / h

## 5. Still shaky

- Mixing the head count h (3) into ONE head's matrix shape
- Treating ROWs x COLUMNs as if it must equal the list length
- A single list has no ROWs or COLUMNs (it prints `torch.Size([6])`)
- Phrasing answers in words when tired

## 6. Next stream (Day 162)

1. Motivating opener, trigger, stream-safety flag, quick recap
2. Re-post the `torch.cat` prediction question fresh, then he types and runs `Cat_Practice_One.py`
3. Then per-head code (each head's own three matrices, chain per head, join with `torch.cat`)
4. Then the output matrix (heads never talk to each other, so one more matrix mixes them)
5. Then a typed practice file (e.g. `Multihead_Practice_One.py`)

## 7. Remaining after today

Multi-Head Attention is **IN PROGRESS**, then **3 more subcategories**: positional encoding, encoder-decoder, modern improvements (Flash Attention, KV caching, MoE). Then the Dataset class gap-fill, then Project 3 (basic transformer from scratch).
