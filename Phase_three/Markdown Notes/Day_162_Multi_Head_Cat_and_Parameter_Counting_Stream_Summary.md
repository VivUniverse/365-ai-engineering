# Day 162 Stream Summary: Multi-Head Attention, `torch.cat` and Parameter Counting

**Series:** AI Engineering for 365 Days
**Category:** Phase 3 -> The Transformer Architecture -> Multi-Head Attention (in progress)
**Stream title idea:** `Multi-Head Attention: torch.cat & Parameters (Day 162/365) | AI Engineering for 365 Days [Horizontal Stream]`
**Stopped:** tired, by request (honored immediately)

---

## 1. What we covered today

| # | Topic | Status |
|---|---|---|
| 1 | `torch.cat` taught from scratch (problem first, then name) | CLOSED |
| 2 | `torch.stack` refresher, and stack vs cat | CLOSED |
| 3 | A single list has no ROWs or COLUMNs (cold check) | CLOSED, correct cold |
| 4 | Counting stored numbers: one matrix, one head, all heads | CLOSED |
| 5 | Where `torch.randn` and `torch.manual_seed` come in | NOT STARTED (question re-posted next stream) |

---

## 2. `torch.cat`: the problem first

With d_model = 6 and 3 heads, each head hands back a NEW VALUE of 2 numbers. The next step in the transformer needs ONE list of 6 numbers per word, the same length as the embedding that went in. So we have 3 small lists and need 1 list.

| | `torch.stack` | `torch.cat` |
|---|---|---|
| Plain meaning | Pile paper strips on top of each other | Tape paper strips end to end |
| Result from 3 lists of 2 | A table: 3 lines of 2 numbers | ONE line of 6 numbers |
| Formal phrasing | Joins tensors along a NEW dimension | Joins tensors along an EXISTING dimension |

For multi-head, the stacked table is the WRONG result. The word needs one list of 6, so cat is the right tool.

Same bracket style for both: `torch.cat([a, b, c])` and `torch.stack([a, b, c])`.

### Your practice code (typed and run by you)

First run (the example strips):

```python
import torch

strip_a = torch.tensor([11, 12])
strip_b = torch.tensor([13, 14])
strip_c = torch.tensor([15, 16])

print(torch.stack([strip_a, strip_b, strip_c]))
print(torch.cat([strip_a, strip_b, strip_c]))
```

Real output: stack gave `[[11, 12], [13, 14], [15, 16]]`, cat gave `[11, 12, 13, 14, 15, 16]`.

Second run (`Cat_Practice_One.py`, the real heads):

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

Your real output:

```
tensor([[4, 7],
        [6, 3],
        [2, 9]])
torch.Size([3, 2])
tensor([4, 7, 6, 3, 2, 9])
torch.Size([6])
```

Both predictions were made BEFORE running: `[4, 7, 6, 3, 2, 9]` and shape `[6]`. Both were right.

Notes:
- cat keeps the order of the brackets: head_1's numbers first, then head_2's, then head_3's. Nothing is added or mixed.
- `[6]` is how you wrote the shape. Python prints it as `torch.Size([6])`, a shape, not a list.

### Formal phrasing mapped to your run

| Formal phrase | What it means in YOUR run |
|---|---|
| "Concatenate" | Tape end to end: `[4,7]` + `[6,3]` + `[2,9]` |
| "a sequence of tensors" | The bracket list `[head_1, head_2, head_3]` |
| "along an existing dimension" | The line the heads already had; cat adds no new direction, stack does |
| Result | `[4, 7, 6, 3, 2, 9]`, `torch.Size([6])` |

---

## 3. Cold check: ROWs and COLUMNs of `joined`

Your answer: "Joined does not have rows or columns because it is a single list." CORRECT, cold.

- ROWs count the lines. COLUMNs count the numbers inside ONE line.
- `joined` is one line, so `torch.Size([6])` prints just one number.
- `torch.Size([3, 2])` (the stacked table) is ROWs x COLUMNs: 3 lines, 2 numbers each.

---

## 4. Counting stored numbers (parameters)

Setup: d_model = 6, h = 3 heads, head size d_k = 6 / 3 = 2. Each head owns W_Q, W_K, W_V, each 6 ROWs x 2 COLUMNs.

| Step | Question | Your final answer | Reason |
|---|---|---|---|
| 1 | Numbers in ONE matrix | 12 | ROWs x COLUMNs = 6 x 2 |
| 2 | Numbers in ONE head | 36 | 3 matrices x 12 |
| 3 | Numbers in ALL 3 heads | 108 | 3 heads x 36 |

One line: 3 heads x 3 matrices x 12 spots = 108.

### The slip, so you can spot it

Every spot in the grid holds one stored number. The COLUMNs number (2, the numbers coming OUT) or the ROWs number (6, the numbers coming IN) is only half the grid. Slips today: "2", then "6 x 1", then "one matrix has 6 numbers". The fix is the two moves in order:

1. Spots in ONE matrix = ROWs x COLUMNs.
2. Then multiply by how many matrices.

Worked example used (EXAMPLE ONLY): a 2 x 7 matrix stores 14 numbers, and 3 of them store 42.

### Formal phrasing mapped to your numbers

| Formal phrase | In YOUR numbers |
|---|---|
| "a weight matrix of shape (6, 2)" | 6 ROWs (numbers IN) x 2 COLUMNs (numbers OUT) |
| "parameters per weight matrix" | 6 x 2 = 12 |
| "parameters per head" | 3 matrices x 12 = 36 |
| "total attention parameters (multi-head)" | 3 heads x 36 = 108 |

### Free fact

A single big head with d_k = 6 would have 3 matrices of 6 x 6 = 36 each, and 3 x 36 = 108 too. Three small heads store exactly as many numbers as one big head, and you get three readings for the same cost.

---

## 5. Remaining before Project 3

| # | What's left | Status |
|---|---|---|
| 1 | Multi-Head Attention: per-head chain in code with `torch.cat`, output matrix, typed practice file | IN PROGRESS (3 small steps left) |
| 2 | Positional encoding (word order gets lost, so we put it back) | not started |
| 3 | Encoder-decoder and cross-attention | not started |
| 4 | Modern improvements: Flash Attention, KV caching, Mixture of Experts | not started |
| 5 | Datasets/DataLoaders gap-fill (the Dataset class) | not started |
| Project 3 | Basic transformer from scratch in PyTorch | after all of the above |

Reading the 2017 paper stays off-stream. Estimate to finish Phase 3: around Day 165-175 (an estimate, not a promise).

---

## 6. Next stream (Day 163)

1. Motivating opener, the exact trigger, stream-safety flag, quick recap.
2. Question to answer first: have you already worked with `torch.randn` and `torch.manual_seed`, or do you need them taught from scratch?
3. Then: each head owns its own W_Q, W_K, W_V (each 6 x 2), runs the chain you already know, and `torch.cat` joins the three NEW VALUEs back into 6 numbers.
4. Then: the hole concatenation leaves (heads never talk to each other), and the typed practice file.

## 7. Files from today

- `Cat_Practice_One.py` (in `Phase_three/Python_files`): typed, run, output verified.
