# Day 192 Stream Summary: Feed-Forward in Code (Part A CLOSED), Add & Norm Started

**Series:** AI Engineering for 365 Days
**Where:** Phase 3 → Project 3 (generate) → Step 4 (one block in code)
**Count (steps, not minutes):** Project 3 = 7 steps, 3 CLOSED, 4 remaining. Step 4 = 5 parts (A to E), **1 closed (A)**, 4 remaining (B to E).

---

## 1. Opener recap (numbers on screen)

| Where | What we had |
|---|---|
| Step 3 (CLOSED) | words `[2, 2, 8]` + position block `[2, 8]` = `[2, 2, 8]` |
| nn.Linear (earlier stream) | teacher story: scores `[20, 90]` → `[41, 62, 55]` → plus bonus `[42, 67, 57]` |
| The rule | `layer(word) = word @ layer.weight.T + layer.bias` |

---

## 2. ReLU written in PyTorch (CLOSED, no typing, by your call)

You said you had worked with ReLU but did not know whether it was `nn.ReLU` or `torch.relu`. Two ways to write the same thing:

| Form | How it works |
|---|---|
| `torch.relu(word)` | one direct call |
| `nn.ReLU()` | create the layer object once, then call it: `relu_layer(word)` |

- Your prediction for `word = [-6.0, 2.5, -0.5, 7.0]`: `torch.Size([4])` and `[0, 2.5, 0, 7.0]` for both forms. **Correct.**
- You pointed out that typing it would waste energy better spent on complex concepts. Conceded, closed without typing.
- Missing fact: PyTorch prints `tensor([0.0000, 2.5000, 0.0000, 7.0000])` (cosmetic).
- `nn.ReLU()` (the layer object) reappears in **Part E**, when the Block becomes a class.

---

## 3. Feed-forward in code (Part A CLOSED)

File: `Feed_Forward_Step4.py` in `Phase_three/Python_files` (the terminal showed `Forward_Step4.py` only because the copy-paste dropped "Feed_"; the screenshot confirmed the real name).

```python
import torch

word = torch.tensor([5.0, 2.0])

W_1 = torch.tensor([[1.0, -1.0, 2.0],
                    [0.0,  1.0, 1.0]])
W_2 = torch.tensor([[1.0, 0.0],
                    [2.0, 1.0],
                    [0.0, 1.0]])

step_one = word @ W_1
relu_step = torch.relu(step_one)
step_two = relu_step @ W_2

print(step_one)
print(relu_step)
print(step_two)
print(step_two.shape)
print(step_one.shape)
print(relu_step.shape)
```

**Your real output** (matched the hand computation from the start of the stream):

| Line | Result | Shape |
|---|---|---|
| `word` | `[5.0, 2.0]` | `[2]` |
| `step_one = word @ W_1` | `[5., -3., 12.]` | `[3]` |
| `relu_step = torch.relu(step_one)` | `[5., 0., 12.]` | `[3]` |
| `step_two = relu_step @ W_2` | `[5., 12.]` | `[2]` |

The math inside (every step):

| Stage | Math | Result |
|---|---|---|
| `[5, 2] @ W_1`, spot 1 | 5×1 + 2×0 | 5 |
| spot 2 | 5×(-1) + 2×1 | -3 |
| spot 3 | 5×2 + 2×1 | 12 |
| ReLU | `[5, -3, 12]` | `[5, 0, 12]` |
| `[5, 0, 12] @ W_2`, spot 1 | 5×1 + 0×2 + 12×0 | 5 |
| spot 2 | 5×0 + 0×1 + 12×1 | 12 |

Rule you confirmed: **rows = IN, columns = OUT.** W_1 `[2, 3]` has 3 columns, so 3 numbers come out. W_2 `[3, 2]` has 2 columns, so 2 numbers come out. Shape in = shape out (`[2]` in, `[2]` out).

---

## 4. The lesson of the stream: `@` flips nothing

- First answer said `@` "transposes the rows and columns that needed to be matched". **Wrong.** `@` never changes either side. You then said you had mixed it up with `nn.Linear`, where YOU type `.T`.
- Your own red error (an earlier run where `torch.relu(word)` was typed instead of `torch.relu(step_one)`) is the proof: the list had 2 numbers, W_2 wanted 3, PyTorch refused (`1x2` and `3x2`). You diagnosed that yourself.
- **TEST:** write the two shapes side by side and look at the two numbers touching in the middle (the LEFT tensor's last number and the RIGHT tensor's first number). Match = it works, and the answer is the outer numbers. No match = crash.

| Line | Left | Right | Touching in the middle | Comes out |
|---|---|---|---|---|
| `word @ W_1` | `[2]` | `[2, 3]` | 2 and 2, match | `[3]` |
| `relu_step @ W_2` | `[3]` | `[3, 2]` | 3 and 3, match | `[2]` |
| your red error | `[2]` | `[3, 2]` | 2 and 3, no match | crash |

---

## 5. Formal phrasing (mapped onto your code)

| Formal word | Your code |
|---|---|
| "two linear transformations" | `word @ W_1` and `relu_step @ W_2` |
| "with a ReLU in between" | `torch.relu(step_one)` |
| "applied to each word independently" | the same W_1 and W_2 on each word's list, one word at a time |
| shape in = shape out | `[2]` in, `[2]` out |

> *"A position-wise feed-forward network applies two linear transformations with a ReLU in between, independently to each token's vector."*

The `nn.Linear(2, 3)` → ReLU → `nn.Linear(3, 2)` version of this chain moves into **Part E** (typed once there). The count stays the same.

---

## 6. Part B started: residual add + layer norm in code

**Category switch announced:** Phase 3 → Project 3 → Step 4 → Part B.

The hand math on `[5, 2]` and the `[5, 12]` your code printed:

| Stage | Math | Result |
|---|---|---|
| residual (add back): word + feed-forward output | 5+5, 2+12 | `[10, 14]` |
| mean (the average) | (10 + 14) / 2 | 12 |
| centered (each number minus the mean) | 10-12, 14-12 | `[-2, 2]` |
| spread (how far the numbers sit from the average) | squares `[4, 4]`, average 4, sqrt | 2 |
| divide centered by spread | -2/2, 2/2 | `[-1, 1]` |

- Asked whether you had seen `nn.LayerNorm`: **"I have not."** Taught as NEW.
- `nn.LayerNorm(2)` creates the layer object. The **2 is the length of one word's list** (d_model), NOT the number of words. `norm_layer(added)` then runs mean, centered, spread, divide on that word.
- Assigned `Residual_Norm_Step4.py` (below). **Not typed yet**: you stopped exhausted. Re-posted fresh next stream.

```python
import torch
import torch.nn as nn

word = torch.tensor([5.0, 2.0])
ff_out = torch.tensor([5.0, 12.0])

added = word + ff_out

norm_layer = nn.LayerNorm(2)
normed = norm_layer(added)

print(added)
print(normed)
print(normed.shape)
```

Heads-ups given: the printed `normed` has a tail like `grad_fn=<NativeLayerNormBackward0>` (the layer has learnable numbers, like the `nn.Linear` grid), and the values may differ from the hand math in a far decimal place (a tiny safety number stops division by zero).

---

## 7. Notes and free corrections

- **Wording:** the two touching numbers are the left tensor's columns (its last number) and the right tensor's rows (its first number). "Same number of columns" is only half of it.
- Shape prediction for the feed-forward code was skipped (not chased; your printed shapes showed the answer). You added extra shape prints on your own: good habit.
- Variable renames (`relu_step`, `step_two`) are fine as long as the roles stay straight.
- Still pending own-words cold checks (offered only when they fit): `nn.Linear` on new numbers, broadcasting, why the position list is added after the lookup.

---

## 8. Where we stop and what is next

| Part | What | Status |
|---|---|---|
| A | nn.Linear + feed-forward in code | **CLOSED** |
| B | residual add + layer norm in code | **IN PROGRESS** (`Residual_Norm_Step4.py` assigned, not run) |
| C | the causal mask (`torch.tril`) | not started |
| D | masked attention in code | not started |
| E | the Block as an `nn.Module` class | not started |

Next stream: motivating opener, trigger, short recap with numbers, then `Residual_Norm_Step4.py` FIRST (fresh brain = new thing first).
