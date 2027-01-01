# Day 164: Multi-Head Attention, One Head's Full Chain From Random Numbers

**Category:** Phase 3 → The Transformer Architecture → Multi-Head Attention
**Status at stream end:** One head's full chain from random numbers is **CLOSED**. Heads 2 and 3 (the function idea) is **STARTED**, with one question still open.

---

## 1. What we worked on

| # | Topic | Result |
|---|---|---|
| 1 | Refresher on the four lines that finish self-attention (`raw_scores`, `scaled_scores`, `weights`, `new_value`) | Done, using the Day 160 hand numbers |
| 2 | What `.T` does to a shape | Done: `[3, 2]` becomes `[2, 3]` |
| 3 | What d_k is | Done: how many numbers sit inside ONE KEY |
| 4 | Multihead_Practice_Two code: typed, run, shapes checked | Closed, all four shapes match |
| 5 | Shape of the ANSWER of a list x matrix line | Missed twice, full re-teach, then rebuilt in your own words |
| 6 | Heads 2 and 3: why a function beats pasting the chain 3 times | Started, one question open |

---

## 2. The four lines, in plain words

Hand numbers (your Day 160 chain): q_1 = [2, 4], key_table = [[3,1],[2,0],[2,1]], value_table = [[4,2],[6,4],[1,0]].

| Line | What it does | Result |
|---|---|---|
| `raw_scores = q_1 @ key_table.T` | Word 1's QUERY dot-producted with every word's KEY: one RAW SCORE per word | [10, 4, 8] |
| `scaled_scores = raw_scores / 1.4142` | Shrinks each RAW SCORE by sqrt(d_k) | [7.0711, 2.8285, 5.6569] |
| `weights = torch.softmax(scaled_scores, dim=0)` | e^ each score, divide by the SUM of the e^ numbers: WEIGHTs that add to 1 | [0.7952, 0.0114, 0.1933] |
| `new_value = weights @ value_table` | Each VALUE x its WEIGHT = CONTRIBUTION, then add the CONTRIBUTIONs | [3.4429, 1.6362] |

**Formal name:** scaled dot-product attention, softmax( Q · Kᵀ / √d_k ) · V

| Formal piece | In your file |
|---|---|
| Q · Kᵀ | `q_1 @ key_table.T` |
| / √d_k | `/ 1.4142` (d_k = 2) |
| softmax( ) | `torch.softmax(..., dim=0)` |
| · V | `weights @ value_table` |

---

## 3. What `.T` does to the shape

`key_table` is `torch.Size([3, 2])`. `.T` stands each ROW up as a COLUMN, giving `torch.Size([2, 3])`.

```
key_table        key_table.T
[3, 1]           [3, 2, 2]
[2, 0]           [1, 0, 1]
[2, 1]
```

Why the flip is needed: q_1 has 2 numbers IN, so the matrix needs 2 ROWs. After the flip, each COLUMN is ONE word's KEY, which is one recipe, which gives one RAW SCORE.

`.T` appears **once** in the whole file, in the `raw_scores` line.

## 4. What d_k is

d_k = how many numbers sit inside ONE KEY. Here d_k = 2 (each KEY like [3,1] has 2 numbers). It is NOT the word count (3). It comes from the head size: d_k = d_model / h = 6 / 3 = 2, and sqrt(2) = 1.4142.

---

## 5. Multihead_Practice_Two code (you saved and ran it as Multihead_Practice_Three.py)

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

**Your real output:**

```
torch.Size([3, 2])
torch.Size([3])
torch.Size([3])
torch.Size([2])
tensor([-2.1980,  0.2495])
```

Your typed code was identical to the pasted code, with no dropped lines. The floats are random, so we verify by **shapes**.

---

## 6. The big lesson: shape of the ANSWER, not the shape of the matrix

You slipped on this three times (`new_value` twice, `raw_scores` once), then you named the mistake yourself: "I gave the shape of the matrix, rather than the shape of what came out."

**The method (four steps):**

| Step | What happens |
|---|---|
| 1. Count the numbers IN | These are the numbers in the LIST |
| 2. Match them to ROWs | Each recipe needs one partner per number IN, so the ROWs get USED UP |
| 3. Count the COLUMNs | Each COLUMN is ONE recipe, giving ONE number OUT |
| 4. Read the printing rule | A single list prints ONE number: `torch.Size([n])` |

**EXAMPLE ONLY** (made-up numbers): list [1, 0, 2] times a 3 x 2 matrix [[2,1],[5,0],[3,4]]:
- COLUMN 1 = [2, 5, 3]: 1x2 + 0x5 + 2x3 = **8**
- COLUMN 2 = [1, 0, 4]: 1x1 + 0x0 + 2x4 = **9**
- Answer: [8, 9], which prints `torch.Size([2])`. The matrix is 3 x 2, but the ANSWER is a single list of 2.

**Formal phrasing:** a vector of length n times a matrix of shape (n, m) yields a vector of length m.

Applied to your file:

| Line | List IN | Matrix | Answer |
|---|---|---|---|
| `raw_scores = q_1 @ key_table.T` | 2 numbers | `[2, 3]` | `torch.Size([3])` |
| `new_value = weights @ value_table` | 3 numbers | `[3, 2]` | `torch.Size([2])` |

**Wording note:** the INs are the **numbers in the list**, not the ROWs. Those numbers get matched against the ROWs, and that is why the ROWs get used up.

---

## 7. Predictions scorecard

| Prediction | Your answer | Verdict |
|---|---|---|
| `key_table.shape` | 3 rows x 2 columns | Right. Better reason: 3 KEYs, 2 numbers inside each KEY, and `stack` piles them into a table |
| `new_value.shape` | first `[3, 2]`-style reasoning, then "3, 2" | Missed twice, then right after the re-teach: `torch.Size([2])` |
| `raw_scores.shape` | 2, 3 | Missed (gave the matrix shape), then self-diagnosed. Right answer: `torch.Size([3])` |
| `weights.shape` | 3 | Right. Softmax never changes how many items there are |

---

## 8. Heads 2 and 3: the function idea (started)

**The problem:** three heads means the 7-line chain 3 times, which is 21 nearly identical lines. Fix a line in head 1, forget head 3, and Python raises no error. Head 3 just computes the wrong thing quietly.

**The fix:** write the chain ONCE inside a function.

```python
def one_head(e_1, e_2, e_3, W_Q, W_K, W_V):
    q_1 = e_1 @ W_Q
    key_table = torch.stack([e_1 @ W_K, e_2 @ W_K, e_3 @ W_K])
    value_table = torch.stack([e_1 @ W_V, e_2 @ W_V, e_3 @ W_V])
    raw_scores = q_1 @ key_table.T
    scaled_scores = raw_scores / 1.4142
    weights = torch.softmax(scaled_scores, dim=0)
    new_value = weights @ value_table
    return new_value

head_1 = one_head(e_1, e_2, e_3, W_Q, W_K, W_V)
```

| Formal phrase | In the code |
|---|---|
| Each head applies the same attention computation | the one function `one_head`, written once |
| with its own learned projection matrices W_Q, W_K, W_V | the three matrices handed in at each call |
| to the same input embeddings | `e_1, e_2, e_3` |

**Correction from the stream:** the number of heads is how many times you **CALL** the function, not one of the six inputs. Three heads means three calls.

**Open question for next stream:** if head 2 must produce a *different reading* of the same sentence than head 1, which group of inputs would you hand it something different from (the three word lists, or the three matrices), and which stays identical? One sentence of reason, in your own words.

*(The function code above is a preview. You have not typed or run it yet.)*

---

## 9. What is solid vs. what to keep an eye on

**Solid:** one head's full chain in code, the shapes `[3, 2]`, `[3]`, `[3]`, `[2]`, the `.T` flip, d_k, the refresher on all four lines, `torch.manual_seed` once at the top.

**Watch:**
- Shape of the ANSWER vs. the shape of the matrix in a list x matrix line (slipped 3 times today, now rebuilt in your words)
- INs are the numbers in the list, not the ROWs
- Number of heads = number of calls, not a function input
- Right answers with thin reasons (the `key_table` reason today)

---

## 10. Where we are

**Multi-Head Attention, 3 steps left:**
1. Finish heads 2 and 3 (the function, three calls, `torch.cat` into ONE list of 6)
2. The output matrix W_O (the hole `torch.cat` leaves: heads never talk to each other)
3. A full typed multi-head practice file

**Then 4 more pieces:** positional encoding, encoder-decoder, modern improvements (Flash Attention, KV caching, MoE), the Dataset gap-fill. After that comes **Project 3**.

**Transformer map:** 1 self-attention (DONE) → 2 query/key/value (DONE) → **3 multi-head (in progress)** → 4 positional encoding → 5 encoder-decoder → 6 modern improvements.

---

## 11. Stream notes

- **Stream-safety:** the terminal prompt and tracebacks show your Windows user-folder path. Flagged at the start of the stream; it showed again in the output you pasted. Whether it is public is your call.
- **Copyright:** everything today was hand-made or self-generated: made-up example numbers and seeded `torch.randn` tensors. Nothing from outside was used.
