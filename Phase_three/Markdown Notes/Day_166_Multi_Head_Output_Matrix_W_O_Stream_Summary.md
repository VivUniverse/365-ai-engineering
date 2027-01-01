# Day 166: Multi-Head Attention Closed, the Output Matrix W_O (Stream Summary)

**Series:** AI Engineering for 365 Days | **Day:** 166 / 365
**Category path:** Phase 3 → The Transformer Architecture → Multi-Head Attention (**CLOSED today**) → Positional Encoding (introduced, not started)

---

## Today in one line

The three heads are joined with `torch.cat`, but `cat` leaves them separate. We fixed that with the **output matrix W_O** (6 ROWs x 6 COLUMNs): `final = joined_values @ W_O`. You typed and ran the full file, and every output matched.

---

## 1. Recap at the open

- One head's full chain is closed. The function is written **once**, and the number of heads = the number of **CALLS**.
- All nine matrices come from **ONE seeded stream** (`torch.manual_seed(42)` at the top).
- The shrink goes **BEFORE** softmax, and a variable that is computed but never read fails silently.
- `torch.cat` joined three heads into **ONE list of 6 numbers = d_model**.

---

## 2. The problem: the heads never talk after `cat`

Three heads each handed back 2 numbers for one word:

| Head | Found |
|---|---|
| Head 1 | [3, 1] |
| Head 2 | [2, 5] |
| Head 3 | [0, 4] |

After `torch.cat`: **[3, 1, 2, 5, 0, 4]**. Spots 1-2 come ONLY from head 1, spots 3-4 ONLY from head 2, spots 5-6 ONLY from head 3.

**Your answer:** spot 1 holds nothing from head 2 or head 3, because `cat` only taped the lists together and nothing was merged. **Right.**

| Plain | Formal |
|---|---|
| `cat` tapes three blocks end to end, nothing mixes | concatenation has **no cross-head interaction** |

---

## 3. The fix: one recipe that reads ALL six spots

A **recipe** = one list of partners, matched to the spots of the list IN, products added into ONE number OUT (a partner of 0 means "ignore this spot").

You ran the recipe **[2, 0, 0, 1, 0, 3]** on **[3, 1, 2, 5, 0, 4]**:

| Spot | Calculation | Result |
|---|---|---|
| 1 | 3 x 2 | 6 |
| 2 | 1 x 0 | 0 |
| 3 | 2 x 0 | 0 |
| 4 | 5 x 1 | 5 |
| 5 | 0 x 0 | 0 |
| 6 | 4 x 3 | 12 |

**6 + 5 + 12 = 23.** Right. You marked positions 1, 4 and 6 yourself: ONE output number pulled from head 1, head 2 AND head 3.

---

## 4. The shape of W_O

Need: **6 numbers IN** (the joined list) and **6 numbers OUT** (d_model, the length the next step expects).

**Rule (Day 161):** ROWs = numbers IN, COLUMNs = numbers OUT.

| Count | Why |
|---|---|
| **6 ROWs** | one partner per spot of `joined_values` |
| **6 COLUMNs** | each COLUMN is one recipe, and one recipe gives ONE number OUT |

**W_O = 6 x 6, `torch.Size([6, 6])`.** It is square because the list that comes OUT must be d_model = 6 numbers again.

**How you got there:**
- First answer mixed the **list** (`joined_values`, `torch.Size([6])`, no ROWs or COLUMNs) with the **matrix** W_O. A worked re-teach followed with EXAMPLE ONLY numbers: [5, 2, 4] with [[1, 2], [3, 0], [0, 1]] gives [11, 14], a 3 x 2 matrix.
- Second answer guessed 6 x 2. Your own sentence "each number that goes out is a recipe" was the key. The "2" was d_k, the size of ONE head. W_O works on the joined list, so it works at d_model size.
- Trace nudge: 6 numbers OUT = 6 recipes = 6 COLUMNs. You: "Ohh, so is the shape 6,6". **Closed.**

**The name:** **W** = weights (stored numbers the optimizer nudges), **O** = it sits at the **output** end of multi-head. It is a matrix that takes a list in and gives a list out. It is not "the output".

| Plain | Formal |
|---|---|
| W_O mixes the three blocks | **output projection matrix**, d_model x d_model |
| its 36 spots are stored numbers the optimizer nudges | **learned** parameters |
| every recipe reads all six spots | mixes the concatenated head outputs |

---

## 5. Multiplying by W_O: the answer's shape

`final = joined_values @ W_O`

- **Your good question:** "what part of syntax is stored in `final`?" **Answer:** none of the syntax. Python computes the RIGHT side first (`joined_values @ W_O` runs the recipes), then **catches** the resulting list of numbers in the name on the left. Same idea as `return` caught in a variable.
- **Prediction:** `final.shape` is `torch.Size([6])`. **Right.**
- **Sharper reason:** "list times matrix gives the shape of the list" only works here because W_O is square. The real reason is the Day 164 steps: the 6 numbers IN are matched to the 6 ROWs (ROWs **used up**), each of the 6 COLUMNs = one recipe = one number OUT, and a single list prints ONE number.
- **Cold check on NEW numbers:** a list of 5 numbers times a 5 x 3 matrix gives `torch.Size([3])`. **Right, with the right reason** (5 ROWs = numbers IN, 3 COLUMNs = numbers OUT). You slipped on this 3 times on Day 164, so **SHAPE OF THE ANSWER is CLOSED.**
- "Canceled out" is informal. Better: the 5 ROWs are **used up** (the inner dimensions match and are **contracted**, summed over); what is left is the outer dimension.

| Plain | Formal |
|---|---|
| list of n x matrix with n ROWs and m COLUMNs gives a list of m | (n) @ (n, m) → (m) |

---

## 6. Chat side request: summary of the stream

Announced the category switch, gave the stream recap table, and one line for chat: *"Multi-head attention joins the heads with `cat`, but that leaves them separate, so we multiply by a 6x6 output matrix W_O whose every recipe reads all six numbers and mixes the heads."* Switched back and continued.

---

## 7. The full practice file: `Multihead_Practice_Five.py`

Location: `Phase_three/Python_files`. You typed it and ran it with `py`; it matched the pasted code line for line.

```python
import torch

torch.manual_seed(42)

# three words, 6 numbers each (d_model = 6)
e1 = torch.randn(6)
e2 = torch.randn(6)
e3 = torch.randn(6)

# nine matrices, 6 ROWs x 2 COLUMNs each (d_k = 2), in this order
W_Q1 = torch.randn([6, 2])
W_K1 = torch.randn([6, 2])
W_V1 = torch.randn([6, 2])
W_Q2 = torch.randn([6, 2])
W_K2 = torch.randn([6, 2])
W_V2 = torch.randn([6, 2])
W_Q3 = torch.randn([6, 2])
W_K3 = torch.randn([6, 2])
W_V3 = torch.randn([6, 2])

# output matrix, AFTER the nine
W_O = torch.randn([6, 6])


def one_head(W_Q, W_K, W_V):
    query_1 = e1 @ W_Q
    key_table = torch.stack([e1 @ W_K, e2 @ W_K, e3 @ W_K])
    value_table = torch.stack([e1 @ W_V, e2 @ W_V, e3 @ W_V])
    raw_scores = query_1 @ key_table.T
    scaled_scores = raw_scores / 1.4142
    weights = torch.softmax(scaled_scores, dim=0)
    new_value = weights @ value_table
    return new_value


new_value1 = one_head(W_Q1, W_K1, W_V1)
new_value2 = one_head(W_Q2, W_K2, W_V2)
new_value3 = one_head(W_Q3, W_K3, W_V3)

joined_values = torch.cat([new_value1, new_value2, new_value3])
final = joined_values @ W_O

print(new_value1)
print(new_value2)
print(new_value3)
print(joined_values.shape)
print(final)
print(final.shape)
```

**Your real output:**

```
tensor([-2.1980,  0.2495])
tensor([2.6073, 2.1552])
tensor([0.9493, 1.5838])
torch.Size([6])
tensor([-4.1917, -0.7591,  1.7429, -1.7997,  6.3842, -1.5868])
torch.Size([6])
```

**Output check:**
- Head 1 matches Day 164. Heads 2 and 3 match Day 165 exactly.
- W_O sits **below** the nine matrices on purpose. A random call added BELOW never changes the earlier numbers (Day 163: the "finger" had already read them), and your output proves it.
- The 6 numbers in `final` mean nothing yet, because W_O's 36 spots are random. Training nudges them.

---

## 8. Stored-number count for multi-head attention

| Item | Count |
|---|---|
| one matrix (6 x 2) | 12 |
| one head (W_Q, W_K, W_V) | 36 |
| three heads | 108 |
| W_O (6 x 6) | 36 |
| **total with W_O** | **144** |

---

## 9. Vocabulary from today

| Word | Meaning |
|---|---|
| **recipe** | one list of partners = one COLUMN of a matrix; gives ONE number OUT |
| **concatenation** | tape lists end to end, no mixing |
| **W_O / output projection matrix** | d_model x d_model matrix that mixes the joined heads |
| **used up / contracted** | the ROWs matched to the numbers IN disappear into the sum |
| **bound** | `final` is bound to (catches) the output tensor |

---

## 10. Honest notes (for next time)

- **Shape reading:** the list has no ROWs or COLUMNs; the matrix does. The answer's shape comes from numbers OUT, not from the list's length.
- **The "2" trap:** d_k belongs to ONE head's matrices; W_O works at d_model size. Never mix the head count into one matrix's shape.
- **Wording slips (free notes only):** recipe called "Matrix"; "characters" instead of numbers; "O" is the output end, not "the output".
- Still worth ONE cold check next time: the matrix-shape rule on a brand-new in/out pair.

---

## 11. Where we stand

**Closed:** Multi-Head Attention (function, three calls, `cat`, W_O, full file).

**Remaining before Project 3 (4 pieces):**
1. **Positional encoding** (next): the hole is that attention knows WHAT the words are but not their ORDER.
2. Encoder-decoder
3. Modern improvements (Flash Attention, KV caching, MoE)
4. Dataset gap-fill

Then **Project 3**: a basic transformer from scratch in PyTorch. Paper reading stays off-stream.

**Next stream (Day 167):** first question is posted fresh: have you seen positional encoding before, or should it be taught from scratch?

*Everything used today (examples, numbers, code, analogies) was hand-made or self-generated, so the copyright-free rule is intact.*
