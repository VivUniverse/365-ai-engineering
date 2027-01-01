# Phase 3 — Tensors (Session 3)

## What a Tensor Is

A tensor is PyTorch's single data structure for holding numbers, no matter how many dimensions they're arranged in.

- **Scalar** — a single number (0D)
- **Vector** — a list of numbers (1D)
- **Matrix** — a table, rows and columns (2D)
- **Higher dimensions** — stacks of matrices (3D, 4D, and beyond)

**Formal phrasing:** *"A tensor is a generalization of scalars, vectors, and matrices to N dimensions."*

- scalars = a single number
- vectors = a list of numbers
- matrices = a table
- generalization to N dimensions = it doesn't stop at 2D — it can keep stacking upward

## Why Tensors Exist (Instead of Plain Python Lists)

1. **Speed** — Python lists loop through elements one at a time. Tensors use optimized, compiled code that does math on the entire grid at once.
2. **GPU support** — Tensors can be moved onto a GPU, built for doing massive amounts of math in parallel. This is what makes large-scale neural network training feasible.
3. **Autograd** — Tensors can automatically track and calculate their own gradients during math operations. This is the direct link forward to `∂error/∂weight` from Session 2, and the whole reason PyTorch exists.

## Creating Tensors

Pattern: `module_name.function_name(the_thing)`

```python
import torch

single_tensor = torch.tensor(3)
tensor_vector = torch.tensor([1, 2, 3])
tensor_matrix = torch.tensor([
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9]
])
```

Output:
```
tensor(3)
tensor([1, 2, 3])
tensor([[1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]])
```

**Common mistake to watch for:** importing `torch` but never actually calling `torch.tensor()` on your data — plain Python ints/lists will print like normal data with no tensor wrapper at all.

## Shape and Dimensions — `.shape` and `.ndim`

- `.ndim` — how many dimensions a tensor has (a single number: 0, 1, 2, 3...)
- `.shape` — the exact size of each dimension

```python
print(single_tensor.shape)   # torch.Size([])
print(single_tensor.ndim)    # 0

print(tensor_vector.shape)   # torch.Size([3])
print(tensor_vector.ndim)    # 1

print(tensor_matrix.shape)   # torch.Size([3, 3])
print(tensor_matrix.ndim)    # 2
```

**The pattern:** the number of values *inside* `torch.Size([...])` tells you the dimension count, and always matches `.ndim`.
- Empty `[]` → 0D (scalar)
- One value `[3]` → 1D (vector, length 3)
- Two values `[3, 3]` → 2D (matrix, 3 rows × 3 columns)

**Key distinction:** `[1, 2, 3]` (1D, shape `(3,)`) and `[[1, 2, 3]]` (2D, shape `(1, 3)`) hold identical values but are different shapes — one is a flat list, the other is a table with exactly one row.

## Next Session

More tensor creation methods (zeros/ones/rand), basic tensor operations/math, and beginning to build toward **autograd** (`requires_grad=True`, `.backward()`) — the direct payoff connecting back to the `∂error/∂weight` formula from Session 2.
