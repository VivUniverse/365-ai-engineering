# Day 165 — Multi-Head Attention: One-Head Function, Three Calls, and the Join (Stream Summary)

**Series:** AI Engineering for 365 Days
**Category:** Phase 3 → The Transformer Architecture → Multi-Head Attention (step d2 part 2)
**How it ended:** stopped by your request. The join step is CLOSED. The W_O question was posed but left unanswered.

---

## 1. The stream at a glance

| # | What we did | Status |
|---|---|---|
| 1 | Opening: trigger, stream-safety flag (terminal path), recap, category | Done |
| 2 | Which inputs change for head 2 (word lists vs matrices) + what `return` does | CLOSED |
| 3 | Refresher: where `1.4142` comes from | Done |
| 4 | Problem first: function written once, three CALLS, nine matrices from one seeded stream | CLOSED |
| 5 | Side question from chat: ReLU vs softmax (where each goes) | CLOSED |
| 6 | Side question from chat: what `dim=0` does in the weights line | CLOSED |
| 7 | `Multihead_Practice_Four.py`: you wrote the whole program yourself, found a real bug by tracing, fixed it, added the join | CLOSED |
| 8 | Count of what is left before positional encoding | Given |
| 9 | W_O (output matrix): asked if you've seen it | OPEN, unanswered (tired stop honored, no question) |

---

## 2. Q1 and Q2: head 2 and `return`

**Q1:** Head 2 must give a different reading of the same sentence. Which group changes: the three word lists (`e_1, e_2, e_3`) or the three matrices (`W_Q, W_K, W_V`)?

- Your answer: the **matrices** differ, because the recipes are what produce a different reading. Different embeddings would only change the numbers flowing through the same recipes. **RIGHT.**
- Free note: head 2 reads the SAME sentence, so the three word lists must stay identical. Different words would be a different sentence, not a different reading of it.

**Q2:** What happens at `return new_value`?

- Your answer: it hands the list back, and we store it in a variable when we call the function. **RIGHT.**

**The point of the function:** pasting the 7-line chain three times is clumsy, so write it once and **call** it three times. **The number of heads = the number of CALLS**, not a function input.

---

## 3. Refresher: where 1.4142 comes from

| Step | In your chain | Result |
|---|---|---|
| d_k = numbers inside ONE KEY | `key_table` is [3, 2], so each KEY has 2 numbers | 2 |
| sqrt(d_k) | calculator: 2, then the square-root key | 1.41421..., rounded to **1.4142** |
| Divide each RAW SCORE | Day 160 RAW SCOREs 10, 4, 8 | 7.0711, 2.8285, 5.6569 |

- In the function, `1.4142` is typed directly because d_k is 2 for every head (d_model 6 ÷ h 3). A different d_k would need a different number.

| Plain version | Formal version |
|---|---|
| Shrink the RAW SCOREs by the square root of how many numbers sit inside one KEY | Scaled dot-product attention: scores are divided by the square root of the key dimension d_k before softmax |

---

## 4. Side question from chat: ReLU vs softmax

**Category switch:** Multi-Head Attention → Building Networks → Activation Functions (earlier work: ReLU from the MLP arc, Day 110; softmax from Days 153-159 and the attention WEIGHTs).

**ReLU on your own Day 110 numbers:** x = [4, 1], `A @ x = [7, -5]` becomes `[7, 0]` after ReLU. Without ReLU `B @ [7, -5] = 11`, with ReLU `B @ [7, 0] = 21`. **11 ≠ 21.** ReLU is the BEND that stops two layers from collapsing into ONE matrix.

**Softmax, EXAMPLE ONLY:** `[3, 1, 0]` gives e^ numbers 20.09, 2.718, 1.0 (total 23.81) and WEIGHTs `[0.8438, 0.1142, 0.0420]`, which add to 1.

| | ReLU | Softmax |
|---|---|---|
| Looks at | each number ALONE | the WHOLE list |
| Output | any size, no sum rule | between 0 and 1, adds to 1 |
| Job | the bend between layers | probabilities for each option |
| Goes | inside the network, between hidden layers | on the final layer for multi-class outputs (and inside attention for WEIGHTs) |

- A network predicting a plain number (like a price) uses neither on the final layer.
- With `nn.CrossEntropyLoss`, the model ends at the final layer's RAW SCOREs, with NO softmax in the model (Day 148 "no double softmax").

**Your answer:** ReLU "between the hidden layers and the final layer to help them blend" (placement right, reason thin: matrix multiplication already combines numbers; ReLU BENDS so the layers don't collapse). Softmax "decides stuff" (right instinct, but you said what it's for, not WHERE: at the very END; the word you wanted was **probabilities**; you then pick the biggest, the argmax).

**Your chat's answer:** placement right. Fix: "optimize" is the wrong word for ReLU. The OPTIMIZER (SGD) optimizes by nudging weights; ReLU just bends.

```python
output = layer1(x)
output = torch.relu(output)             # ReLU after hidden layer 1
output = layer2(output)
output = torch.relu(output)             # ReLU after hidden layer 2
output = layer3(output)                 # final layer: 3 RAW SCOREs (cat, dog, bird)
probs = torch.softmax(output, dim=1)    # END: 3 probabilities adding to 1
```

| Plain version | Formal version |
|---|---|
| ReLU bends the numbers between layers so stacked layers don't collapse into one | ReLU is an element-wise non-linear activation, f(x) = max(0, x), applied in hidden layers |
| Softmax turns the final list of RAW SCOREs into WEIGHTs that add to 1 | Softmax normalizes a vector of logits into a probability distribution; the predicted class is the argmax |

**Line for your chat:** "ReLU goes INSIDE the network to bend things between layers. Softmax goes at the END when you need to pick one of several options."

---

## 5. Side question from chat: what `dim=0` does in the weights line

- `dim` tells softmax which direction to walk when it builds each GROUP (the numbers added up to make 1).
- In the weights line, `scaled_scores` is ONE single list (shape [3]), so `dim=0` means the GROUP is the whole list. Day 160 numbers: `7.0711, 2.8285, 5.6569` become `0.7952, 0.0114, 0.1933`.
- A single list has only direction 0. `dim=1` on it would throw an error.
- In a table: `dim=0` walks top to bottom (GROUP = a COLUMN); `dim=1` walks left to right (GROUP = a ROW).
- Cosmetic: the argument is `dim`, not `dims`.

---

## 6. `Multihead_Practice_Four.py`

**You wrote the entire program yourself** (besides `6` and `(6, 2)` you did not refer to the pasted syntax), and explained it to your chat as you typed.

**Seed experiment (your own):** without `torch.manual_seed` every run gave different numbers; with the seed, repeated runs gave identical numbers. That is the Day 163 reproducibility idea, shown by you.

**The first version ran clean, and still had a logic bug:**

```python
scaled_score = raw_scores / 1.4142
weights = torch.softmax(raw_scores, dim=0)    # reads raw_scores, NOT scaled_score
```

- The shrink was computed and then **never read**, so it was silently discarded. All shapes still printed correctly, so only tracing could find it (same family as the Day 111 `torch.relu(output)` that was computed and thrown away).
- You traced it in two steps: softmax reads `raw_scores`; then `scaled_score` appears once and nothing reads it. **"OHHH."**
- Fix (yours): `weights = torch.softmax(scaled_score, dim=0)`.

**Corrections to your reasoning (logic, so strict):**

| You said | Correct version |
|---|---|
| "add the smallest number in the softmax" | The shrink is a **divisor**: sqrt(d_k) = 1.4142 |
| "avoid all the weights being close to 1" | WEIGHTs add to 1, so they can't all be near 1. The risk is ONE giant winner near 1 and the rest near 0 |
| "not a huge difference" | Mild at d_k = 2, but large at d_k = 64 |

Day 159/160 chain, same RAW SCOREs with and without the shrink:

| | WEIGHTs | NEW VALUE |
|---|---|---|
| Unscaled | 0.8789, 0.0022, 0.1189 | [3.6475, 1.7665] |
| Scaled | 0.7952, 0.0114, 0.1933 | [3.4429, 1.6362] |

**Final code (fixed, with the join):**

```python
import torch

torch.manual_seed(42)

def one_head(e1, e2, e3, W_Q, W_K, W_V):
    key_table = torch.stack([e1 @ W_K, e2 @ W_K, e3 @ W_K])
    value_table = torch.stack([e1 @ W_V, e2 @ W_V, e3 @ W_V])

    q_1 = e1 @ W_Q

    raw_scores = q_1 @ key_table.T
    scaled_score = raw_scores / 1.4142
    weights = torch.softmax(scaled_score, dim=0)
    new_value = weights @ value_table

    return new_value

e1 = torch.randn(6)
e2 = torch.randn(6)
e3 = torch.randn(6)

W_Q1 = torch.randn([6, 2])
W_K1 = torch.randn([6, 2])
W_V1 = torch.randn([6, 2])

W_Q2 = torch.randn([6, 2])
W_K2 = torch.randn([6, 2])
W_V2 = torch.randn([6, 2])

W_Q3 = torch.randn([6, 2])
W_K3 = torch.randn([6, 2])
W_V3 = torch.randn([6, 2])

new_value1 = one_head(e1, e2, e3, W_Q1, W_K1, W_V1)
new_value2 = one_head(e1, e2, e3, W_Q2, W_K2, W_V2)
new_value3 = one_head(e1, e2, e3, W_Q3, W_K3, W_V3)

joined_values = torch.cat([new_value1, new_value2, new_value3])
print(new_value1.shape)
print(new_value2)
print(new_value3)
print(joined_values.shape)
```

**Real output (after the fix, seed 42):**

```
torch.Size([2])
tensor([2.6073, 2.1552])
tensor([0.9493, 1.5838])
torch.Size([6])
```

- Before the fix (shrink discarded) heads 2 and 3 were `[2.6093, 2.1605]` and `[1.0955, 1.7213]`. The change after the fix is the shrink taking effect.
- Floats are random, so they're verified by SHAPES: one head `[2]`, joined `[6]`.
- Why `[6]`: three lists of 2 taped end to end in the EXISTING dimension make ONE list of 2 + 2 + 2 = 6. A single list has no ROWs or COLUMNs. 6 = h x d_k = 3 x 2 = d_model, which is why multi-head joins with `cat`: the next step needs ONE list of d_model numbers.
- Skipped on this file: your written predictions (noted, not chased).
- Cosmetic: `scaled_score` is singular while `raw_scores` is plural. Harmless.

---

## 7. Where we are (count)

**Multi-Head Attention: 2 steps left, then positional encoding.**

| # | Step |
|---|---|
| 1 | The output matrix **W_O**: the fix for the heads never talking to each other (new idea: asked if you've seen it, then problem first) |
| 2 | A full typed practice file that puts it all together |

After Multi-Head is CLOSED: **positional encoding** (the hole: attention treats the words as an unordered pile) → encoder-decoder → modern improvements (Flash Attention, KV caching, MoE) → Dataset gap-fill → **Project 3**. Paper reading is off-stream.

---

## 8. Housekeeping

- **Stream safety:** your Windows user-folder path (OneDrive Desktop location) appears in the terminal prompt and in every traceback. Flagged at the start; your call whether it is public.
- **Copyright-free rule:** everything today was hand-invented numbers, self-generated random tensors, or your own earlier numbers. Nothing from the paper on screen.
- Day 164 file `Multihead_Practice_Three.py` can optionally be renamed to Two (your call).

---

## 9. Next stream (Day 166)

1. Motivating opener, trigger, stream-safety flag, quick recap.
2. Category: Multi-Head Attention → W_O. First re-posted question: have you seen the **output matrix W_O** before, or should it be taught from scratch?
3. Then the full practice file, then positional encoding.
