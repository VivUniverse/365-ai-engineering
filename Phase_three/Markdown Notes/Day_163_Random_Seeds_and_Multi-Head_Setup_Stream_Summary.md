# Day 163: Random Seeds and Multi-Head Setup (Stream Summary)

**Series:** AI Engineering for 365 Days
**Category:** Phase 3 → The Transformer Architecture → Multi-Head Attention (step d2, in progress)
**How the stream ended:** stopped tired, by your request (an honest stop, not a skip)

---

## 1. What you worked on, in order

1. Opened with the exact trigger, the stream-safety flag (your terminal prompt shows your Windows folder path), and a recap: the attention chain, head size = d_model / h = 6 / 3 = 2, each head's matrices are 6 x 2 = 12 stored numbers (36 per head, 108 for 3 heads), and `torch.cat` tapes three heads of 2 numbers into one list of 6.
2. Told me you had worked with `torch.randn` but never with `torch.manual_seed`. Learned `torch.manual_seed` from scratch and ran `Seed_Practice_One.py`.
3. Asked why the seed line appeared twice, and later why your output differed when there was only one seed. Both questions led to the same lesson (section 2).
4. Predicted the shapes in `Multihead_Practice_One.py` (W_Q, W_K, W_V and the query). Asked why the query has 2 numbers and why only W_Q's shape was printed.
5. Asked how many concepts remain before positional encoding (section 7).
6. Was handed `Multihead_Practice_Two.py` (one head's full chain with random numbers), but stopped tired before reading it. It waits for next stream.

---

## 2. New concept: `torch.manual_seed`

**The problem:** `torch.randn` picks NEW random numbers on every run. Fix a typo, rerun, and every number changes, so on stream you cannot tell whether your fix did anything.

**The anchor: a finger on one long fixed list.**
- `torch.randn(2, 5)` reads the next 10 numbers at the finger, then moves the finger forward by 10.
- `torch.manual_seed(42)` puts the finger back on spot 42, a fixed starting spot.

| Rule | What it means |
|---|---|
| Put ONE seed line at the TOP, before the first random call | the whole file gives the same numbers on every run |
| Two random calls in the same run get different numbers | the finger keeps moving forward |
| A second seed line puts the finger back | the next call repeats the earlier numbers (a demo only) |
| Order matters | add a new `torch.randn` ABOVE an old one and the old one's numbers change |
| Every run restarts | the seed line puts the finger back on spot 42 at the start of EVERY run |

**Two meanings of "the same numbers" (your own question found this):**
1. Same across RUNS: yes, one seed at the top gives you this.
2. Same between two calls INSIDE one run: no, only a second seed line would do that.

**Why multi-head wants different numbers in each matrix, but the same set on every run:** if all the matrices held identical numbers, every head would read the sentence the same way and having several heads would be pointless. One seed at the top gives different matrices, repeated identically on every run.

**Formal phrasing, mapped onto your file:**

| Formal phrase | Plain meaning in your file |
|---|---|
| "Setting a random seed" | `torch.manual_seed(42)`, finger back on spot 42 |
| "makes random number generation reproducible" | same code gives the same numbers on every run |
| "pseudo-random" | looks random, but it is one fixed long list read in order |

---

## 3. Your real outputs

**Two seeds (both tensors identical):**

```
tensor([[ 0.3367,  0.1288,  0.2345,  0.2303, -1.1229],
        [-0.1863,  2.2082, -0.6380,  0.4617,  0.2674]])
tensor([[ 0.3367,  0.1288,  0.2345,  0.2303, -1.1229],
        [-0.1863,  2.2082, -0.6380,  0.4617,  0.2674]])
```

**One seed (second tensor differs, because the finger had moved 10 spots):**

```
tensor([[ 0.3367,  0.1288,  0.2345,  0.2303, -1.1229],
        [-0.1863,  2.2082, -0.6380,  0.4617,  0.2674]])
tensor([[ 0.5349,  0.8094,  1.1103, -1.6898, -0.9890],
        [ 0.9580,  1.3221,  0.8172, -0.7658, -0.7506]])
```

---

## 4. Shapes: why the query has 2 numbers

| Piece | What it is | Why |
|---|---|---|
| `embedding` | list of 6 numbers | the 6 numbers going IN |
| `W_Q` | 6 ROWs x 2 COLUMNs, `torch.Size([6, 2])` | each COLUMN is one recipe, and a recipe needs one partner per number going in, so 6 ROWs; 2 COLUMNs = 2 recipes |
| `query` | list of 2 numbers, `torch.Size([2])` | each recipe produces one number, so 2 numbers come OUT; a single list has no ROWs or COLUMNs |

- `W_K` and `W_V` are built with the identical line `torch.randn(6, 2)`, so both are `torch.Size([6, 2])` as well.
- Why only W_Q was printed first: no deep reason. It was picked as the representative, and the file also printed `key.shape` and `value.shape`. Your instinct to check all three was good.

| Formal phrase | Plain meaning in your file |
|---|---|
| "projects the embedding from d_model = 6 down to d_k = 2" | list of 6 in, list of 2 out |
| "a linear projection with weight matrix W_Q ∈ R^(6x2)" | W_Q is 6 ROWs x 2 COLUMNs |
| "query vector of dimension d_k" | the list of 2 numbers, `torch.Size([2])` |

---

## 5. Files from this stream (folder: `Phase_three/Python_files`)

| File | Status |
|---|---|
| `Seed_Practice_One.py` | typed and run, real output above |
| `Multihead_Practice_One.py` | given; you predicted every shape correctly; code and output not sent |
| `Multihead_Practice_Two.py` | given, NOT typed or run yet |

**`Seed_Practice_One.py` (the version I gave):**

```python
import torch

torch.manual_seed(42)
first = torch.randn(2, 5)
print(first)
print(first.shape)

torch.manual_seed(42)
second = torch.randn(2, 5)
print(second)
```

**`Multihead_Practice_One.py`:**

```python
import torch

torch.manual_seed(42)

embedding = torch.randn(6)

W_Q = torch.randn(6, 2)
W_K = torch.randn(6, 2)
W_V = torch.randn(6, 2)

query = embedding @ W_Q
key = embedding @ W_K
value = embedding @ W_V

print(W_Q.shape)
print(W_K.shape)
print(W_V.shape)
print(query.shape)
print(key.shape)
print(value.shape)
```

**`Multihead_Practice_Two.py` (waiting for next stream):**

```python
import torch

torch.manual_seed(42)

e_1 = torch.randn(6)
e_2 = torch.randn(6)
e_3 = torch.randn(6)

W_Q = torch.randn(6, 2)
W_K = torch.randn(6, 2)
W_V = torch.randn(6, 2)

q_1 = e_1 @ W_Q

key_table = torch.stack([e_1 @ W_K, e_2 @ W_K, e_3 @ W_K])
value_table = torch.stack([e_1 @ W_V, e_2 @ W_V, e_3 @ W_V])

raw_scores = q_1 @ key_table.T
scaled_scores = raw_scores / 1.4142
weights = torch.softmax(scaled_scores, dim=0)
new_value = weights @ value_table

print(key_table.shape)
print(raw_scores.shape)
print(weights.shape)
print(new_value.shape)
print(new_value)
```

Earlier work this file reuses (no re-teach): list x matrix with `@`, `torch.stack`, `.T`, dividing by sqrt(d_k) = 1.4142, softmax with `dim=0`, `weights @ value_table`.

---

## 6. Small notes (free notes, no more rounds)

- `torch.Size` has a capital S.
- Your `Seed_Practice_One.py` was missing the `print(first.shape)` line from the code I pasted. When you type, compare your file against the pasted code line by line.
- Your reason for "run 2 matches run 1" was close: it is not that the finger is still 10 spots forward. Every run starts from scratch, and the seed line puts the finger back on spot 42 at the start of EVERY run.
- You answered "if the second seed line is deleted, does `second` equal `first`?" by running it: no.

---

## 7. Where we are

**Multi-Head Attention: 3 small steps left**

| # | Step | Status |
|---|---|---|
| 1 | Finish step (d2): one head's chain with random numbers (`Multihead_Practice_Two.py`), then heads 2 and 3 and `torch.cat` to join the three NEW VALUEs | IN PROGRESS |
| 2 | The hole concatenation leaves: heads never talk to each other, so an output matrix mixes them | not started |
| 3 | A typed practice file that puts the whole multi-head pipeline together | not started |

**After Multi-Head: 4 more pieces.** Positional encoding, encoder-decoder, modern improvements (Flash Attention, KV caching, MoE), and the Dataset gap-fill. Then Project 3 (a basic transformer from scratch in PyTorch).

---

## 8. Next stream (Day 164)

1. Quick recap, then `Multihead_Practice_Two.py` gets re-posted in full, with two written predictions waiting for you:
   - What does `print(key_table.shape)` show? Give your reason in one sentence, using how many KEYs there are and how many numbers sit inside ONE KEY.
   - What does `print(new_value.shape)` show?
2. Then heads 2 and 3 and `torch.cat`, then the output matrix, then the full practice file.

---

## 9. Resources used

Everything this stream was self-generated: `torch.randn` numbers and hand-written toy code. No outside datasets, images, or text. Copyright-free rule satisfied.

You asked "when do we ever add it?" and "why is my output different?" instead of just nodding along. Keep asking exactly like that.
