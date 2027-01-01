# Session 7 — Completing the Training Loop: Optimizer Step

**Phase 3 — Deep Learning & Neural Architectures**
**Topic:** Forward pass, loss, backward pass (recap) + optimizer step (new) — full training loop, hand-verified and code-verified.

---

## 1. Recap coming in

Sessions 1–6 had already built: neurons, layers, weights/biases, derivatives/gradients from zero, PyTorch install, tensors, tensor creation methods, element-wise math, matrix multiplication, autograd (`requires_grad=True`, `.backward()`, `.grad`, power rule verified two ways), and the first 3 steps of the training loop:

1. **Forward pass** — run input through the model with current weights → get a prediction
2. **Loss** — compare prediction to target
3. **Backward pass** (`.backward()`) — trace back through operations, compute exact gradients into `.grad`

Step 4 — the **optimizer step** — was the one missing piece. That was today's focus.

---

## 2. Learning rate — built from the fog-on-the-hill picture

New formula introduced:

```
new_weight = old_weight − (learning_rate × gradient)
```

- `gradient` → the slope felt underfoot (already known from autograd/`.grad`)
- `learning_rate` → **how big a step to take** downhill
- Too big a learning rate → overshoot past the valley floor, possibly landing somewhere worse
- Too small → correct direction, but painfully slow progress

**Key clarification reached through guided pushback:** the learning rate is NOT about "forward vs backward" direction (the `−` sign already handles direction). Its actual job is controlling the **size** of the step, to avoid overshooting past the correct weight value. First-pass answers were surface-level ("we move forward, not backward") — corrected by comparing real numbers with vs. without the learning rate multiplied in, which made the size-control role concrete.

**Final correct statement (in his own words):**
> "We multiply our gradient by our learning rate in order to control our step. The duty that the learning rate is in charge of is to keep our step small enough to avoid overshooting."

---

## 3. New PyTorch syntax (genuinely new — shown directly, not guessed blind)

- `torch.optim.SGD([weight], lr=0.01)` — **creates** the optimizer object. Does NOT compute anything by itself. Takes a list of weights it's allowed to update, and the learning rate.
- `optimizer.step()` — **this** is the line that actually runs the `new_weight = old_weight − (lr × gradient)` formula and overwrites the weight.
- `optimizer.zero_grad()` — clears `.grad` back to zero before the next `.backward()` call. Needed because PyTorch **accumulates** gradients by default across multiple `.backward()` calls — without this, gradients would stack incorrectly across epochs.
- **SGD** = Stochastic Gradient Descent — "gradient descent" is exactly the downhill-stepping process already understood; "stochastic" refers to using random batches of data (noted, not deep-dived).

---

## 4. Run 1 — zero-movement case (real code, real output)

```python
weight = torch.tensor(5.0, requires_grad=True)
target = 10.0
optimizer = torch.optim.SGD([weight], lr=0.01)

output = weight * 2
loss = (output - target) ** 2
loss.backward()
optimizer.step()

print(weight)
```

Then wrapped in a `for epoch in range(5)` loop with `optimizer.zero_grad()` added.

**Real output:** `weight` stayed at `5.0`, `loss` stayed at `0.0`, across all 5 epochs.

**Why, traced by hand:**
- `output = weight * 2 = 10.0`
- `loss = (10.0 − 10.0)² = 0`
- `.backward()` computes `weight.grad` using the reused power-rule piece: derivative of `(something)²` w.r.t. that something is `2 × something`, where `something = (output − target)`. So `weight.grad = 2 × (10.0 − 10.0) = 0`.
- `optimizer.step()`: `5.0 − (0.01 × 0) = 5.0` → no movement, because there was no error left to correct (bottom of the valley, flat ground, matches the fog-on-the-hill picture from Session 1).

This was flagged as the key insight of the session: the "boring" zero-movement case is actually the clearest possible proof of the mechanism, because it isolates what "no error left to fix" looks like numerically.

**Also clarified this run:** `.item()` — a tensor method (NOT a dict method) that extracts a single plain Python number out of a scalar tensor, used purely for cleaner printing (`weight.item()` vs. printing the full `tensor(5., requires_grad=True)` wrapper).

---

## 5. Run 2 — real movement case (hand-traced, one full epoch)

New values: `weight = 3.0`, `target = 10.0`, `lr = 0.01`. Same structure (`output = weight * 2`, `loss = (output − target) ** 2`).

Hand-traced step by step, self-correcting arithmetic slips along the way (mis-multiplied `2 × -4` as `-2` before catching it as `-8`; initially stopped mid-formula on the optimizer step before completing the subtraction):

1. **Forward:** `output = 3.0 × 2 = 6.0`
2. **Loss:** `(6.0 − 10.0)² = 16.0` (also correctly reasoned that `(target−output)²` and `(output−target)²` give the same result here since squaring erases the sign — but confirmed the code's actual order is `(output − target)`, kept for consistency going forward)
3. **Backward:** `weight.grad = 2 × (output − target) = 2 × (6.0 − 10.0) = 2 × -4 = -8.0`
4. **Optimizer step:** `new_weight = 3.0 − (0.01 × -8.0) = 3.0 − (-0.08) = 3.0 + 0.08 = 3.08`

Correctly reasoned the direction made sense: `output` needs to increase toward `target = 10.0`, and since `output = weight × 2`, `weight` needed to increase too — which it did (`3.0 → 3.08`).

---

## 6. Vocabulary

- **Epoch** — one full pass through the training loop (forward → loss → backward → optimizer step). `for epoch in range(5)` = run the full cycle 5 times. (Note for later: in real training with actual datasets, one epoch technically means one full pass through *all* training data — but for this single-example case, one loop iteration = one epoch is the correct mental model for now.)

---

## 7. Status at end of session

**The full 4-step training loop is now complete, hand-verified, and code-verified**, in both a zero-movement case and a real-movement case:

1. Forward pass
2. Loss
3. Backward pass (including the actual math behind `.grad`, not just "it exists")
4. Optimizer step (`torch.optim.SGD`, `.step()`, `.zero_grad()`)

Self-assessed as understanding "the whole thing now" — confident stopping point, verified through his own hand-traced arithmetic rather than just accepting an explanation.

**One honest gap flagged for later, not urgent:** full chain rule (loss depending on output depending on weight — more than one link) has not been taught as its own formal topic yet. Today's `.grad` reasoning worked by reusing the power-rule piece because this example only had one real link in the chain. Real neural networks have many layers, so full chain rule will come up eventually — noted so it doesn't surprise him later, not a gap in today's material.

**Next session picks up:** Building Networks From Scratch — MLPs (per the Phase 3 syllabus), unless something else is flagged first. Open with a recap of this session (optimizer step, learning rate's real job, both runs) before proceeding.
