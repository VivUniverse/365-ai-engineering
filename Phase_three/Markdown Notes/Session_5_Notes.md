# AI Engineering for 365 Days — Session 5 Notes
**Phase 3: Deep Learning & Neural Architectures**
**Topic: Matrix Multiplication + Autograd Introduction**

---

## Recap: Where Session 4 Left Off
- Tensor creation methods: `torch.zeros()`, `torch.ones()`, `torch.rand()`
- Learned that `torch.rand()` must be stored in a variable if you need to reference the *same* random values more than once — otherwise every call generates new random numbers
- Element-wise math: `+`, `*`, `/` all operate position-by-position between two same-shaped tensors

---

## Part 1: Matrix Multiplication

### Why It's a Different Operation
Element-wise `*` (from last session) multiplies matching positions directly — position [0,0] times position [0,0], nothing more.

**Matrix multiplication is NOT that.** It takes an entire **row** from the first matrix and an entire **column** from the second matrix, multiplies them number-by-number, and **adds** the products into a single number.

### The Core Mechanic — Smallest Example
```
Matrix A (1 row, 2 columns):   [1, 2]
Matrix B (2 rows, 1 column):   [3]
                                [4]
```
Row × column, multiply pairs, add:
```
(1 × 3) + (2 × 4) = 3 + 8 = 11
```

### Scaling Up — Multiple Rows
```
Matrix A (2 rows, 2 columns):     Matrix B (2 rows, 1 column):
[1, 2]                             [5]
[3, 4]                             [6]
```
Each row of A gets its own row × column calculation against B:
```
Row 1: (1×5) + (2×6) = 5 + 12 = 17
Row 2: (3×5) + (4×6) = 15 + 24 = 39
```
Result:
```
[17]
[39]
```

### The Shape Rule
If A is shaped `(m, n)` and B is shaped `(n, p)` — **the inner numbers (`n`) must match** — the result is shaped `(m, p)`.

- Output row count comes from A
- Output column count comes from B
- If the inner dimensions don't match, PyTorch throws an error — there's no valid row × column pairing possible

### Syntax
```python
result = torch.matmul(tensor_a, tensor_b)
# or, equivalent shorthand:
result = tensor_a @ tensor_b
```

### Worked Example (real code, real output)
```python
import torch

tensor_a = torch.tensor([[22, 33, 44], [2, 6, 9]])   # shape (2, 3)
tensor_b = torch.tensor([[43], [11], [12]])            # shape (3, 1)

result = tensor_a @ tensor_b
```
**Hand-calculated prediction:**
```
Row 1: (22×43) + (33×11) + (44×12) = 946 + 363 + 528 = 1837
Row 2: (2×43) + (6×11) + (9×12)   = 86 + 66 + 108   = 260
```
**Real output:**
```
tensor([[1837],
        [ 260]])
torch.Size([2, 1])
2
```
Confirmed: shape `(2,3) @ (3,1) = (2,1)` exactly as the rule predicts. `@` and `torch.matmul()` produce identical results — they're two syntaxes for the same operation.

---

## Part 2: Autograd Introduction

### The Connection Back to Session 2
Session 2 hand-derived: **∂error/∂weight = 2×(output−target)×input**. The self-identified gap at the time was *not* the arithmetic — it was not yet having enough exposure to know when/how to trust that formula. Autograd is where that exposure starts: PyTorch can calculate that derivative automatically, without hand-deriving it — but only for tensors explicitly flagged for tracking.

### The Core Mechanism
```python
x = torch.tensor(3.0, requires_grad=True)
y = x ** 2
y.backward()
print(x.grad)
```

- **`requires_grad=True`** — tells PyTorch to track every operation performed on this tensor, building a hidden record of how it was built
- **`y = x ** 2`** — squares it; because `x` is being tracked, PyTorch silently records "y came from squaring x"
- **`.backward()`** — triggers **backpropagation**: walks *backward* through the recorded operations, applying derivative rules at each step (the chain rule, for multi-step real networks), to calculate how much `y` changes for a tiny nudge in `x`
- **`.grad`** — where the calculated result gets stored after `.backward()` runs

### What a Derivative Actually Means (Rebuilt From Scratch)
A derivative answers: **"If I nudge THIS thing slightly, how much does THAT other thing change, and in what direction?"** (General definition — not specific to error/weight, that's just one application of it.)

**Grounded in a real hand-nudge test:**
- `z = 5`, `w = z² = 25`
- Nudge `z` to `5.01` → `w` becomes `5.01² = 25.1001`
- `z` moved by `0.01`; `w` moved by roughly `0.1001` — about **10x** as much
- That ratio (~10) is the derivative — the *exact* sensitivity, which the power rule calculates precisely without needing to nudge-and-measure by hand

### The Power Rule
For `x^n`, the derivative is `n × x^(n-1)`.
- Squaring (`n=2`): simplifies to `2x`
- Cubing (`n=3`): `3 × x²`

**Important distinction:** in "derivative of `x²` is `2x`," the `x` is a placeholder for whatever variable is being raised to a power — not a literal variable named `x` in your code. In the worked example, `z` fills that role. `w` is the *result* of the operation, never the thing you differentiate *with respect to*.

### Rep 1 — Worked and Verified
```python
z = torch.tensor(5.0, requires_grad=True)
w = z ** 2
w.backward()
print(z.grad)
```
**Prediction:** `2 × 5 = 10` (confirmed via hand-nudge test AND the formula)
**Real output:** `tensor(10.)`

Three independent methods — hand-nudge estimate, exact formula, and PyTorch's real autograd computation — all agreed.

### Common Pitfall (caught this session)
`z.grad` and `w`'s literal value are **two completely different things**:
- `w` = the math result (`25` in this example) — nothing to do with gradients
- `z.grad` = the derivative — how sensitive `w` is to changes in `z`

Easy to conflate when moving fast. If this happens, stop and separate the two explicitly before continuing.

---

## Queued for Next Session: Rep 2 (Unfinished)
```python
a = torch.tensor(4.0, requires_grad=True)
b = a ** 3
b.backward()
print(a.grad)
```
**Task:** Predict `a.grad` using the power rule `n × x^(n-1)` with `n=3` (cubing, not squaring this time) — write out the prediction *before* running the code.

---

## Session Status
Ended for a legitimate external reason (college quizzes) — mid-way through the requested repetition reps on autograd. Rep 2 is posed but not yet answered.

**Next session opens with:** recap of this session (matrix multiplication + autograd basics, including the `.grad` vs. literal-value mixup and how it was resolved), then Rep 2.
