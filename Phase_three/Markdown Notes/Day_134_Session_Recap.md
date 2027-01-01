# Day 134 Session Recap — RNN Training Loop, First Code Since Day 131

## Comprehension check closed
The mid-trace question from Day 133 — "why is 10% confidence punished more than double as hard as 20% confidence" — is now fully resolved.

- `-log(0.10) ≈ 2.30`
- `-log(0.20) ≈ 1.61`
- Double of 1.61 is ≈3.22 — so 2.30 is **not** more than double 1.61. The original claim was wrong.
- Correct understanding: 10% confidence *is* punished harder than 20% (lower confidence → higher loss), but not through a clean "double the punishment" relationship. `log` is a curve, not a straight line, so probability and loss don't scale proportionally.

## New concept: the value of `e`
Confirmed genuinely unfamiliar, taught from zero.

- `e ≈ 2.71828...` — a fixed constant, same category as π.
- Landed via the base case `e^1 = e` and the negative-exponent pattern: `e^0=1`, `e^(-1)≈0.37`, `e^(-2)≈0.135`, `e^(-2.3)≈0.10`. More negative exponent → smaller result, shrinking toward 0.
- This connects directly back to `log(x)` = "e to what power gives x" — closed Day 133, now with the missing piece (what `e` actually is) filled in.

## RNN Training Loop — code started
New file: **`RNN_Training_Loop_One.py`**, in `Phase_three/Python_files`.

First code written since Day 131 — three straight conceptual-only sessions (132, 133, most of 134) ended today.

### Closed and code-verified this session:
```python
import torch
import torch.nn as nn

rnn_layer = nn.RNN(input_size=6, hidden_size=5, batch_first=True)

random_layer = torch.randn(1, 4, 6)

loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(rnn_layer.parameters(), lr=0.01)

num_epoch = 10

for epoch in range(num_epoch):
    h_0 = torch.zeros(1, 1, 5)

    output, h_n = rnn_layer(random_layer, h_0)
```

- `nn.RNN(...)` line — written correctly unaided, first attempt.
- `nn.CrossEntropyLoss()` and `torch.optim.SGD(...)` — genuinely new syntax, shown directly and explained line by line.
- **Why the optimizer needs `.parameters()`** — self-derived correctly: without it, the optimizer has no numbers in memory it's allowed to adjust.
- **Hidden-state reset timing** — correctly re-confirmed unaided: reset must happen *before* the forward pass on a new sequence, not after (otherwise the old hidden state already bled into the new sequence).
- `h_0 = torch.zeros(1, 1, 5)` — shape self-derived correctly (hidden_size=5 from the layer, batch_size=1 reasoned from "one sentence at a time").
- Forward pass line — went through several real, self-written bugs, each one traced back and fixed without being handed the answer:
  - `torch.opti.SGD` → `torch.optim.SGD` (typo)
  - `rnn_layer.parameters` → `rnn_layer.parameters()` (missing call parens)
  - `h_0` initially not saved to a variable
  - `h_0` initially not passed into the `rnn_layer(...)` call
  - Only one variable initially capturing a two-value return
  - Reusing `h_0` as the output variable name (self-caught why: would overwrite the reset tensor) → corrected to `h_n`

### Left open, mid-explanation:
The loss calculation step. Re-anchored (after asking for a recap) that:
- `output` shape is `(1, 4, 5)` — all 4 timesteps' hidden states
- `h_n` shape is `(1, 1, 5)` — only the final timestep

Was mid-way through explaining that `CrossEntropyLoss` compares one prediction to one answer at a time, so the full `(1,4,5)` output tensor can't be handed to it in a single shot — something has to happen first (per-timestep handling + aggregation, both closed conceptually back on Day 132). Session paused for fatigue right before this connected back to actual code.

## Session end
Paused for genuine, directly stated fatigue ("I am tired") — respected immediately, no pushback.

## Next session starts with:
1. Quick recap of Day 134
2. Finish explaining why `output`'s full shape can't go into `CrossEntropyLoss` in one shot, and what has to happen instead
3. Write the loss calculation, `.backward()`, and `optimizer.step()` lines to complete the training loop skeleton
4. Once the loop skeleton is closed: LSTM gates are the next major topic on deck
