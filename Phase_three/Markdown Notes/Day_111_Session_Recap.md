# Day 111 — Phase 3, Session 9 Recap
## MLP From Scratch → nn.Linear → Full 2-Layer Automated MLP

---

## 1. Manual MLP Layer (`MLP_from_scratch.py`) — COMPLETE

Built a single neuron layer entirely by hand, no `nn.Linear`.

```python
import torch

weights = torch.rand(4, 3, requires_grad=True)
bias = torch.rand(4, 1, requires_grad=True)
x = torch.tensor([[3], [4], [6]])
x = x.to(torch.float32)  # fixed dtype mismatch: weights=float32, x was int64

neuron_prediction = weights @ x + bias
print(neuron_prediction)
print(neuron_prediction.shape)  # torch.Size([4, 1])
```

**Formula used:** `weight @ x + bias` (manual convention — weight on the left, x as a column vector on the right)

**Bug fixed independently:** `RuntimeError: expected m1 and m2 to have the same dtype`. Root cause: `weights` came from `torch.rand()` (float32 by default), `x` was hand-typed as int64 literals. Fix: `x = x.to(torch.float32)` — reassigned, since `.to()` returns a new tensor rather than modifying in place.

---

## 2. Introducing `nn.Linear`

`nn.Linear(in_features, out_features)` builds a weight tensor and bias tensor internally, with `requires_grad=True` already set.

**Key distinction confirmed:** the constructor args `(in_features, out_features)` are NOT the same as the actual stored weight shape. The real rule:

> **`nn.Linear(in, out)` → `layer.weight.shape` = `(out, in)`**

Confirmed directly via `layer.weight.shape`.

**The formula changes here too** — this was the critical new mechanism taught this session:

> **`nn.Linear` computes `x @ weight.T + bias`** — NOT `weight @ x + bias` like the manual version.
> Input-on-the-left, weight-transposed-on-the-right (PyTorch's batch-of-rows convention).

---

## 3. Single Automated Layer (`MLP_practice_two.py`) — BUG FOUND & FIXED

### The bug
```python
layer = nn.Linear(3, 4)
x = torch.tensor([[3], [4], [5]])
x = x.to(torch.float32)
output = layer(x)
# RuntimeError: mat1 and mat2 shapes cannot be multiplied (3x1 and 3x4)
```

### Root-cause trace (in order, as actually diagnosed)
1. **Dtype was ruled out first** — `x = x.to(torch.float32)` correctly reassigns; `x` genuinely is float32. Confirmed by tracing the reassignment, not assuming.
2. **Real root cause: `x`'s shape was built for the manual formula, not the `nn.Linear` formula.**
   - `x = [[3],[4],[5]]` → shape `(3, 1)` — correct for `weight @ x`, wrong for `x @ weight.T`.
   - `weight.shape = (4, 3)` → `weight.T.shape = (3, 4)` (transpose = swap positions, no meaning involved — purely mechanical).
   - Matmul rule: `(m, n) @ (n, p)` — inner dimensions must match.
   - `x = (3, 1)`, `weight.T = (3, 4)` → inner dims: `1` vs `3` → **mismatch. This was the actual bug.**

### The fix
```python
x = torch.tensor([[3, 4, 5]])   # reshaped to (1, 3) — one row, three columns
x = x.to(torch.float32)
```
Now: `x = (1, 3)`, `weight.T = (3, 4)` → inner dims `3 = 3` → legal. Output shape predicted `(1, 4)`, confirmed by real run:
```
torch.Size([4, 3])
tensor([[0.6100, 1.3830, 0.1683, 0.8196]], grad_fn=<AddmmBackward0>)
torch.Size([1, 4])
```
Prediction matched real output exactly. **Bug closed.**

---

## 4. Full 2-Layer Automated MLP (`MLP_practice_three.py`) — COMPLETE

### Architecture
```
x → layer1 (Linear) → ReLU → layer2 (Linear) → output
```

Mirrors the Day 110 hand-proof: two linear layers with a non-linearity between them, preventing the stack from mathematically collapsing into one single linear layer.

### Shape derivation (done step-by-step before running)
| Step | Operation | Shape |
|---|---|---|
| `x` | input | `(1, 3)` |
| `layer1 = nn.Linear(3, 5)` | `layer1.weight.shape` | `(5, 3)` → `.T` → `(3, 5)` |
| `output1 = layer1(x)` | `(1,3) @ (3,5)` | `(1, 5)` |
| `activated = torch.relu(output1)` | shape unchanged by ReLU | `(1, 5)` |
| `layer2 = nn.Linear(5, 2)` | `layer2.weight.shape` | `(2, 5)` → `.T` → `(5, 2)` |
| `output2 = layer2(activated)` | `(1,5) @ (5,2)` | `(1, 2)` |

### Final working code
```python
import torch
import torch.nn as nn

# Matmul rule: (m,n) @ (n,p) = (m,p)
# Formula: x @ weights.T + bias — what nn.Linear uses

layer1 = nn.Linear(3, 5)
layer2 = nn.Linear(5, 2)
x = torch.tensor([[3, 4, 5]])
x = x.to(torch.float32)

output = layer1(x)
output = torch.relu(output)      # must reassign — torch.relu() does not modify in place
output2 = layer2(output)

print(output.shape)   # torch.Size([1, 5])
print(output2.shape)  # torch.Size([1, 2])
```

### Second bug found and fixed in this file
First draft called `torch.relu(output)` **without reassigning it**:
```python
torch.relu(output)          # return value discarded — did nothing
output2 = layer2(output)    # used the UN-activated output — ReLU never actually applied
```
Shapes still came out "correct" by coincidence (ReLU never changes shape), but the non-linearity silently never entered the computation — network was mathematically equivalent to one collapsed linear layer, the exact failure case proven on Day 110.

**Fix:** `output = torch.relu(output)` — same reassignment pattern as the earlier dtype fix.

Confirmed via real run: `torch.Size([1, 5])`, `torch.Size([1, 2])` — matches predicted shapes, and this time the ReLU actually executed in the chain.

---

## Formulas & Rules Used This Session

| Name | Rule |
|---|---|
| **Manual layer formula** | `weight @ x + bias` |
| **`nn.Linear` formula** | `x @ weight.T + bias` |
| **`nn.Linear` weight shape rule** | `nn.Linear(in, out)` → `weight.shape = (out, in)` |
| **Transpose (`.T`)** | Swaps the two shape positions: `(a, b)` → `(b, a)`. Purely positional — no reference to what the numbers mean. |
| **Matrix multiplication shape rule** | `A @ B` legal only if inner dimensions match: `(m, n) @ (n, p) = (m, p)` |
| **ReLU** | Zeroes out negative values, passes positive values through unchanged. **Never changes tensor shape.** |

---

## Status at End of Session

- ✅ Manual MLP layer — complete, verified
- ✅ Single automated `nn.Linear` layer — bug found (shape mismatch from wrong `x` orientation), fixed, verified
- ✅ Full 2-layer automated MLP with real ReLU non-linearity — bug found (unassigned `torch.relu()` call), fixed, verified
- **MLP-from-scratch arc: CLOSED**

## Next Session — Starting Point (confirmed choice, not yet started)

**Option A selected:** Build a full training loop on this 2-layer MLP — forward pass → loss function → backward pass → optimizer step, using real data, on this exact architecture (`layer1 → ReLU → layer2`).

Resume directly with this — no re-derivation of the shapes above needed, they're confirmed solid.

---

## Standing Rules (confirmed, still in effect)

- **Copyright/resource-use rule:** ALL resources used across this series going forward — datasets, images, any other material — must be copyright-free/open. If something isn't free to use, create it from scratch instead.
- **Stream-safety flagging rule:** Proactively flag anything that should NOT be shown/left visible on screen (credentials, tokens, secrets, personal info not already made public) BEFORE or as it comes up — not just react after the fact.

*(No security-sensitive material came up this session — no flags needed.)*
