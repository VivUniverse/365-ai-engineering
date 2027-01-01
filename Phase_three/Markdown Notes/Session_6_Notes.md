# Phase 3 — Session 6 Notes
**Topics: Autograd Rep 2 (n=3) + Training Loop Introduction**

---

## 1. Autograd Rep 2 — Power Rule with n=3

**Task:**
```python
a = torch.tensor(4.0, requires_grad=True)
b = a ** 3
b.backward()
print(a.grad)
```

**Power rule:** `n × x^(n-1)`

The key fix that unlocked this: **break it into two separate pieces, in order.**
1. Compute `n - 1` first → `3 - 1 = 2`
2. Raise x to that power → `4.0 ^ 2 = 16`
3. Multiply by n → `3 × 16 = 48`

**Grad = 48**

Verified three ways, all agreed:
- **Hand-nudge estimate:** `4**3 = 64`, `4.01**3 = 64.481` → change of `0.481` over `0.01` → ≈48.1
- **Exact formula:** `3 × 4.0^2 = 48`
- **Real PyTorch output:** `tensor(48.)`

**Common trap to watch for next time a formula changes slightly:** it's easy to reuse the *previous* rep's numbers out of habit (n=2 muscle memory) instead of re-reading what the *new* problem actually says (n=3). When a formula has two chained operations (an exponent AND a multiplication), do them as two separate, explicit steps rather than guessing at the combined result.

---

## 2. Why `.grad` Must Be Exact, Not an Estimate

Each weight update becomes the **starting point** for the next gradient calculation. If a gradient is even slightly off:
- Step 2's gradient gets calculated from the *wrong* location left by step 1
- Step 3 builds on step 2's wrong location
- The error **compounds** rather than averaging out

**Conclusion:** imprecise gradients don't just slow training down — they can prevent the model from ever converging to the correct weights at all. This is why `.backward()` computes the exact derivative instead of estimating it.

---

## 3. The Training Loop — 4-Step Cycle

A training loop is the repeated process of a model learning. Four steps, always in this order:

| Step | Name | What happens |
|---|---|---|
| 1 | **Forward pass** | Run the input through the model using current weights → produces a prediction. `output = weight × input + bias` |
| 2 | **Loss** | Compare the prediction to the target (real answer). Measures how wrong the guess was. |
| 3 | **Backward pass** (`.backward()`) | Trace back through the operations that produced the loss, computing the exact gradient for each weight. Stored in `.grad`. |
| 4 | **Optimizer step** | Use the gradient to nudge each weight in the direction that reduces error. |

Then repeat the whole cycle from step 1, using the now-updated weights.

### Why the order is fixed (not arbitrary)
- `.backward()` is called **on the loss** — so the loss has to already exist before you can call it.
- The loss needs an actual **output** to compare against the target — so the forward pass has to happen before loss can be computed.
- Chain: **forward pass → output → loss → `.backward()` → gradients**

### Common mix-up to avoid
The **forward pass** computes the prediction (`weight × input + bias`) — nothing to do with gradients.
The **backward pass** (`.backward()`) does NOT compute the prediction. It only runs *after* the prediction and loss already exist, and its job is strictly to compute gradients.

---

## 4. Loss Function

```
loss = (output − target)²
```

**Why squared?**
1. Makes error always positive — an over-prediction and an under-prediction don't cancel each other out when averaged.
2. Punishes large errors disproportionately more than small ones.

**Connection back to Session 2's formula:**
```
∂error/∂weight = 2 × (output − target) × input
```
The `2 ×` at the front of this formula is literally the power-rule leftover from differentiating the squared loss term — same n=2 power rule used in autograd Rep 1, just applied to `(output − target)` instead of `z`.

---

## Status at end of session
- Autograd repetition block: **CLOSED** (2 reps, both verified three ways)
- Training loop: forward pass, loss, and the forward→loss→backward dependency chain **understood and correctly restated**
- Loss formula and its tie to Session 2: **understood conceptually**, not yet fluent enough to explain back independently — flagged honestly, more exposure needed
- **Next up:** optimizer step, completing the full 4-step loop, then real training-loop code
