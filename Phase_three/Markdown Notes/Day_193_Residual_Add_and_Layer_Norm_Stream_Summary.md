# Day 193 Stream Summary: Residual Add and Layer Norm in Code

**Path:** Phase 3 -> Project 3 (generate) -> Step 4 (ONE block in code) -> **Part B**
**Result:** Part B CLOSED. Step 4 now has A and B closed; C, D, E remain.

---

## 1. Recap at the open (Part A chain, CLOSED Day 192)

| Step | Line | Result | Shape |
|---|---|---|---|
| 1 | `word` | [5, 2] | [2] |
| 2 | `word @ W_1` | [5, -3, 12] | [3] |
| 3 | `torch.relu(...)` | [5, 0, 12] | [3] |
| 4 | `... @ W_2` | [5, 12] | [2] |

## 2. Part B hand math (the target for the code)

| What | Calculation | Result |
|---|---|---|
| Residual (word + layer output) | [5, 2] + [5, 12] | [10, 14] |
| Mean (the average) | (10 + 14) / 2 | 12 |
| Centered | [10 - 12, 14 - 12] | [-2, 2] |
| Square each | [4, 4] | [4, 4] |
| Average of the squares | (4 + 4) / 2 | 4 |
| Spread (how far numbers sit from the average) | sqrt(4) | 2 |
| Divide by the spread | [-2 / 2, 2 / 2] | [-1, 1] |

## 3. Code typed: `Residual_Norm_Step4.py`

```python
import torch
import torch.nn as nn

word = torch.tensor([5.0, 2.0])
ff_out = torch.tensor([5.0, 12.0])

added = word + ff_out

norm_layer = nn.LayerNorm(2)
normed = norm_layer(added)

print(added)
print(norm_layer)   # swapped in by him instead of print(normed.shape)
print(normed)
```

**Real output (his run):**

```
tensor([10., 14.])
LayerNorm((2,), eps=1e-05, elementwise_affine=True, bias=True)
tensor([-1.0000,  1.0000], grad_fn=<NativeLayerNormBackward0>)
```

All matched the hand math. (`normed.shape` is `torch.Size([2])`, the same as `added`: layer norm never changes the shape.)

## 4. Line by line (his question: "why did we create `added`?")

| Line | What happens inside | Numbers |
|---|---|---|
| `word = torch.tensor([5.0, 2.0])` | builds ONE word's list | [5, 2], shape [2] |
| `ff_out = torch.tensor([5.0, 12.0])` | stands in for Part A's feed-forward output | [5, 12], shape [2] |
| `added = word + ff_out` | spot by spot add: 5 + 5, 2 + 12; the name `added` is stuck on the NEW tensor | [10, 14] |
| `norm_layer = nn.LayerNorm(2)` | creates the layer object; **nothing computed yet**; the 2 = length of ONE word's list | none yet |
| `normed = norm_layer(added)` | calls the tool: mean, centered, spread, divide | about [-1, 1] |

**TEST for any variable:** it is the OUT of one line and the IN of a later line. `added` = OUT of `word + ff_out`, IN of `norm_layer(...)`.

## 5. What the printed settings line means

- `(2,)` = length of ONE word's list it works on.
- `eps=1e-05` = the tiny safety number (0.00001); why the output is a hair under 1 but displays as 1.0000.
- `elementwise_affine=True, bias=True` = the layer holds two learnable lists (multiply list [1, 1], add list [0, 0]) that training nudges later.
- `grad_fn=<NativeLayerNormBackward0>` = the tensor remembers it came from a layer norm with learnable numbers; the backward pass (Step 6) uses that.

## 6. The rule that came out of today: `nn.LayerNorm(n)`

**n = the LAST number of the shape = length of ONE word's line (d_model). NOT the number of words.**

| Shape | Words (lines) | Numbers per line | Layer |
|---|---|---|---|
| [3, 2] | 3 | 2 | `nn.LayerNorm(2)` |
| [4, 5] | 4 | 5 | `nn.LayerNorm(5)` (his correct cold answer) |
| [2, 2, 8] (Day 189 result) | 2 x 2 | 8 | `nn.LayerNorm(8)` |

Layer norm works on ONE word's line at a time; each line gets its own mean from only its own numbers:

| Word (one line) | Numbers | Its own mean |
|---|---|---|
| word 1 | [4, 8] | 6 |
| word 2 | [1, 3] | 2 |
| word 3 | [9, 13] | 11 |

## 7. Slips found today and the TESTs that fix them

| Slip | What happened | Reusable TEST |
|---|---|---|
| Ran the wrong file | ran `Feed_Forward_Step4.py` (6 output lines from a 3-print file); found it himself from the clue table | before Enter, match the file name after `py` to the file name on the VS Code tab (second copy-paste file-name slip) |
| Applied the grid rule with no grid | said "14 comes out because columns = OUT, rows = IN" for `norm_layer(added)` | "Is there a grid in this line?" Yes: rows = IN, columns = OUT. No: read the printed output |
| Counted words instead of numbers per line | said `nn.LayerNorm(3)` for shape [3, 2] ("list size 3") | read the LAST number of the shape |
| Output order | wrote [1.0, -1.0] for [-1.0000, 1.0000] | each number keeps its spot: spot 0 (10) is below the average, so it is negative |
| Whole-number tensor | pasted code had `[5, 2]` with no `.0`; `nn.LayerNorm` would crash on it | a dot after the number in the print = decimal tensor |

## 8. Formal AI-engineer phrasing (mapped word by word)

> "Add & Norm: a residual connection followed by layer normalization; each token's vector is normalized across its features to zero mean and unit variance, then scaled and shifted by learned parameters."

| Formal phrase | Plain words | Your run |
|---|---|---|
| residual connection | add the word back to the layer's output | `word + ff_out` = [10, 14] |
| each token's vector | ONE word's line | [10, 14] |
| across its features | the numbers in one word's line (d_model) | `nn.LayerNorm(2)` |
| zero mean | the average of the result is 0 | (-1 + 1) / 2 = 0 |
| unit variance | the spread comes out as 1 | spread of [-1, 1] = 1 |
| scaled and shifted by learned parameters | multiply list [1, 1], add list [0, 0], nudged by training | the `grad_fn` tail |

## 9. Count at stream end

| | |
|---|---|
| Project 3 steps | 7 total, **3 closed, 4 remaining** (Steps 4, 5, 6, 7) |
| Step 4 parts | A CLOSED, **B CLOSED**, C (causal mask), D (masked attention), E (the Block as a class) remaining |

## 10. Next stream (Day 194)

- Switch to **Part C: the causal mask** (`torch.tril`). Softmax reappears (the mask works on the attention table right before softmax).
- One question was left unanswered when he stopped tired: **has he seen `torch.tril` or the causal mask idea before?** ("I have" / "I have not"). Re-pose it fresh first thing.
