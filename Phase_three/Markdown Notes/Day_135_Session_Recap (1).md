# Day 135 Session Recap — RNN Training Loop, Loss Calculation (In Progress)

## What happened this session

Picked up right where Day 134 left off: mid-explanation of why `output`'s full `(1,4,5)` shape can't be handed to `CrossEntropyLoss` in one shot.

### 1. Loss calculation concept — re-explained, mostly landed
- Reconfirmed `output` shape `(1,4,5)`: batch=1, 4 timesteps, 5 possible classes per timestep.
- Confirmed `CrossEntropyLoss` needs **one prediction vs. one answer at a time**, not a bundled sequence.
- Fix outlined conceptually: loop per timestep → calculate individual loss → aggregate (sum/average) into one final number before `.backward()`.
- Self-rated this as "exposure level, not mastered" — accurate, respected as-is, no forced re-teach.

### 2. `torch.randint` — brand new syntax, fully taught
- Requested to understand the whole file top-to-bottom before moving forward — honored fully.
- Walked every existing line (imports, `nn.RNN` construction, `torch.randn` input, loss function, optimizer, epoch loop) — self-rated as "understood in theory, not yet seen running," which is a normal, legitimate gap (not a comprehension failure) — moved on.
- `torch.randint(0, 5, (4,))` broken down piece by piece: generates whole integers, `0` inclusive lower bound, `5` exclusive upper bound, `(4,)` = 4 values.
- **What the `5` represents — took real tracing to land:** first guess was "hidden_size" (wrong — that's internal memory size, not output classes). Second guess was "confidence percentage" (close but imprecise). Rebuilt via a concrete 5-word-vocabulary anchor → correctly landed on: the `5` = number of possible classes/answers to choose from, and `output`'s last dimension holds one raw score per class.
- Quick softmax refresher given on request (raw scores → exponentiate → divide by sum → probabilities summing to 1) — this is what unlocked the "5 = number of classes" realization.
- Fully closed by end of session, confirmed in his own words.

### 3. First real code attempt at the loss loop
Code submitted:
```python
for timestep in output:
    loss = timestep - target
```
- Correctly self-identified this was likely wrong on the `timestep - target` line (subtraction isn't how loss functions work) and pivoted to "we should call `loss_function`" — but couldn't yet recall what goes inside it.
- **Shape-tracing exercise on `for timestep in output:`** — walked via a plain Python nested-list anchor (`[[1,2],[3,4],[5,6]]`) to establish the general "looping over the outer dimension peels it off" rule.
  - First guess for `timestep`'s shape was `(1,4,5)` (wrong — thought nothing changed). Correctly re-derived to `(4,5)` after the list anchor.
  - Realized (self-derived, not told) that this means `timestep` is NOT one timestep at a time — it's all 4 timesteps bundled, just missing the batch dim. This is the real bug in the original attempt.
- Rewrote as a nested loop (`for timestep in output: for step in timestep:`), still unsure of `loss_function()`'s contents.
- **Shape-traced the inner loop too:** first guess for `step`'s shape was `(1,5)` (off by the same "outer dim shrinks to 1" misconception). Corrected using the same peel-off rule to the right answer: `(5,)` — outer dimension disappears entirely, doesn't become a 1.
- Landed on the real problem with the nested-loop approach: `step` alone doesn't carry an index/position, so there's no way to grab the *matching* value out of `target` for that specific timestep.
- This is exactly why `enumerate` (his own first instinct, briefly second-guessed) is the right tool — it hands back both the index and the value together.
- Confirmed prior exposure to `enumerate`, just forgotten — re-anchored via a plain `for index, name in enumerate(names):` example, printing index+value pairs.

## Where it was cut off
Was about to write:
```python
for index, step in enumerate(timestep):
```
as the corrected inner loop line, using `index` to pull the matching `target[index]`, when session was paused for genuine, directly-stated fatigue ("I am tired"). Respected immediately, no pushback.

## Current file state — `RNN_Training_Loop_One.py`
```python
import torch
import torch.nn as nn

rnn_layer = nn.RNN(input_size=6, hidden_size=5, batch_first=True)

random_layer = torch.randn(1, 4, 6)

loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(rnn_layer.parameters(), lr=0.01)
target = torch.randint(0, 5, (4,))

num_epoch = 10

for epoch in range(num_epoch):
    h_0 = torch.zeros(1, 1, 5)
    loss = 0

    output, h_n = rnn_layer(random_layer, h_0)

    for timestep in output:
        for step in timestep:
            loss_function()  # NOT YET CORRECT — needs enumerate + real args, not yet written
```

## Not yet closed
- The corrected `enumerate`-based inner loop line itself (not yet written).
- What actually goes *inside* `loss_function(...)` — needs `step` (one timestep's raw scores) and `target[index]` (that timestep's correct answer) as arguments. Not yet stated or confirmed.
- Aggregating the 4 per-timestep losses into one final number (concept closed since Day 132, not yet written as code in this file).
- `.backward()` and `optimizer.step()` lines (previously understood conceptually, not yet re-typed in this file).
- A complete, runnable training loop.

## Resume point (next session)
1. Quick recap of Day 135 per standing rule.
2. Finish writing the `enumerate`-based inner loop line.
3. Fill in `loss_function(step, target[index])` (or the correct real syntax — confirm exact call signature/unsqueeze needs, since `CrossEntropyLoss` can be picky about shape — this hasn't been verified yet and may need a brief shape-check before running).
4. Aggregate the 4 per-timestep losses (sum or average) into one final `loss` value.
5. Add `.backward()` and `optimizer.step()` to complete the training loop skeleton.
6. Run it for the first time, verify real output.
7. Eventually: LSTM gates as the next major topic (vanishing gradients and grad_fn both already closed and ready to reference).
