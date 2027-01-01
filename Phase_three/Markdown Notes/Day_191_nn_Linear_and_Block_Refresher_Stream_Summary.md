# Day 191 Stream Summary: Block Refresher + nn.Linear

**Category:** Phase 3 → Project 3 (generate, writer only) → Step 4 (ONE block in code) → Part A (`nn.Linear`)

**Count:** Project 3 has 7 steps. 3 CLOSED (Steps 1, 2, 3), 4 remaining. Step 4 is now split into 5 parts, 0 closed, Part A in progress.

---

## 1. Recap of Step 3 (CLOSED Day 189)

| Line of code | What it makes | Shape |
|---|---|---|
| `words = embedding(batch)` (batch = [[0,1],[0,3]]) | each ID's row, looked up alone | [2, 2, 8] |
| `pos = position_list[:2]` | fixed rows for spots 0 and 1 | [2, 8] |
| `result = words + pos` | word row + position row, spot by spot | [2, 2, 8] |

- Position 0 row: [0, 1, 0, 1, 0, 1, 0, 1]. Even spots unchanged, odd spots +1.
- Right-end rule: 8 = 8 and 2 = 2 match from the right end; the leading 2 receives the reuse.

## 2. Zero-assumption check for Step 4

`nn.Module`, `nn.Linear`, `torch.tril`: he could not recall working with any of them, so all three are taught as new, one per part, on small examples first.

## 3. Refresher: residual add, feed-forward, layer norm

He said all three are foggy but do not feel like new concepts, and that typing the syntax should help. He wants ONE explanation per syntax.

**Residual add** (add the original list back)

| Piece | Numbers |
|---|---|
| x (list going IN) | [7, 3] |
| F(x) (what the layer made) | [2, -4] |
| x + F(x) | [9, -1] |

Formal: *"A residual connection adds a layer's input to its output, so the layer learns only a correction."*

**Feed-forward** (same small MLP on each word's list), W_1 = [[1,-1,2],[0,1,1]], W_2 = [[1,0],[2,1],[0,1]], word [5, 2]

| Step | Result |
|---|---|
| times W_1 | [5, -3, 12] |
| ReLU (negatives become 0) | [5, 0, 12] |
| times W_2 | [5, 12] |

Shape in = [2], middle [3], shape out = [2]. The same W_1 and W_2 serve every word ([1, 4] -> [7, 9]).
Formal: *"A position-wise feed-forward network applies the same two-layer MLP independently to each token's vector."*

**Layer norm** on [1, 3, 3, 5]

| Step | Result |
|---|---|
| mean | 3 |
| centered | [-2, 0, 0, 2] |
| spread (squares 4+0+0+4 = 8, 8/4 = 2, sqrt) | 1.4142 |
| divide by spread | [-1.4142, 0, 0, 1.4142] |

Formal: *"Layer normalization rescales each token's vector to zero mean and unit variance."*

**The three in block order, on the word [5, 2]**

| Stage | Result |
|---|---|
| feed-forward on [5, 2] | [5, 12] |
| residual add [5, 2] + [5, 12] | [10, 14] |
| layer norm (mean 12, centered [-2, 2], spread 2) | [-1, 1] |

In the block this "layer, add back, layer norm" pattern happens twice: after masked attention and after the feed-forward.

## 4. Step 4 split into 5 parts

| Part | What | Earlier work that reappears |
|---|---|---|
| A | `nn.Linear`, then feed-forward in code | W_1 and W_2, the word [5, 2] |
| B | residual add + layer norm in code | [7, 3] + [2, -4], list [1, 3, 3, 5] |
| C | the causal mask (`torch.tril`) | softmax |
| D | masked attention in code | the attention chain |
| E | the Block as an `nn.Module` class | classes, `__init__` |

## 5. Part A: `nn.Linear`

**Idea:** `nn.Linear(2, 3)` is a layer that holds a grid of learnable numbers and multiplies a word's list by it.

- 2 = how many numbers go IN. 3 = how many come OUT.
- The grid is stored with one LINE per output spot: 3 lines x 2 numbers.
- It also holds a **bias** (one learnable number per output spot, added after the multiply).
- `nn.Embedding` holds a table you look rows up from. `nn.Linear` holds a grid you multiply by.
- It is the same LIST x MATRIX as W_1, only PyTorch creates the numbers randomly and training nudges them (`requires_grad=True`).
- It reappears as W_Q, W_K, W_V, W_O, the feed-forward matrices, and the output layer in Step 5.

**His W_1 as a grid** (word [5, 2]): lines [1, 0], [-1, 1], [2, 1] give [5, -3, 12], the same as the refresher.

**Code he typed and ran:** `Linear_Practice_One.py` (Phase_three/Python_files)

```python
import torch
import torch.nn as nn

torch.manual_seed(42)

layer = nn.Linear(2, 3)
word = torch.tensor([5.0, 2.0])
output = layer(word)

batch = torch.tensor([[5.0, 2.0], [1.0, 4.0]])

output_batch = layer(batch)

print(layer.weight)
print(layer.bias)
print(output)
print(output.shape)
print(output_batch)
print(output_batch.shape)
```

**His real output**

```
Parameter containing:
tensor([[ 0.5406,  0.5869],
        [-0.1657,  0.6496],
        [-0.1549,  0.1427]], requires_grad=True)
Parameter containing:
tensor([-0.3443,  0.4153,  0.6233], requires_grad=True)
tensor([3.5326, 0.8861, 0.1341], grad_fn=<ViewBackward0>)
torch.Size([3])
tensor([[3.5326, 0.8861, 0.1341],
        [2.5440, 2.8478, 1.0392]], grad_fn=<AddmmBackward0>)
torch.Size([2, 3])
```

**What `layer(word)` did with his numbers** (word = [5.0, 2.0])

| Output spot | Grid line | Multiply each pair, add | Bias | Result | Printed |
|---|---|---|---|---|---|
| 1 | [0.5406, 0.5869] | 2.7030 + 1.1738 = 3.8768 | -0.3443 | 3.5325 | 3.5326 |
| 2 | [-0.1657, 0.6496] | -0.8285 + 1.2992 = 0.4707 | 0.4153 | 0.8860 | 0.8861 |
| 3 | [-0.1549, 0.1427] | -0.7745 + 0.2854 = -0.4891 | 0.6233 | 0.1342 | 0.1341 |

- Last-digit differences: PyTorch keeps more decimals than it prints.
- `output.shape` = [3]: a list of 2 times a grid with 3 lines gives a list of 3.
- `output_batch` = [2, 3]: the same grid and bias run on each word separately. Row 1 equals `output` (same word [5.0, 2.0]); row 2 is the word [1.0, 4.0].
- Formal: *"A linear layer applies a learned affine transformation: output = input times a weight matrix, plus a bias."* (input = `word`, weight matrix = `layer.weight`, bias = `layer.bias`)

## 6. His questions this stream

- Said he typed the code but cannot yet explain it, and asked whether that is normal and whether `nn.Linear` comes back. Answer: yes, normal for brand-new syntax (hands first, explanation after), and it comes back about seven times.
- Written shape prediction was not sent before running (not chased).

## 7. Where we stopped

He stopped exhausted before answering the own-words question:

> In your own words, how did `layer(word)` make output spot 3 (0.1341)? What did it use from `layer.weight`, what did it do with the word [5.0, 2.0], and what did it add at the end?

Re-post it fresh next stream. Reference answer: grid line 3 = [-0.1549, 0.1427]; multiply each pair with the word's numbers and add (5 x -0.1549 + 2 x 0.1427 = -0.4891); then add the bias 0.6233.

## 8. Next stream (his request)

Work on this topic FIRST, right after the recap: finish Part A (`nn.Linear` explained in his own words, then feed-forward in code). Then Parts B to E.
