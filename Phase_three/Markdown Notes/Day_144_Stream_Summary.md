# Day 144 Stream Summary (Session 39)

**Topic:** LSTMs. Theory closed, then the full syntax batch.
**Result:** The LSTM sub-category is **DONE**. Next stream: the transformer architecture.

---

## What happened, in order

1. **Warm-up stress test** (new numbers). Passed, after fixing a dropped minus sign and the labels.
2. **Theory formally closed.** You said it yourself: leftover = c_prev × keep, note = input gate × candidate.
3. **99-pass loop** run. Connected to the LSTM's forget gate.
4. **`nn.LSTM` built** (brand new for you).
5. **Forward pass run**, shapes read.
6. **Full LSTM training loop typed and run** (fixed data).
7. **Commented loop with fresh random data each epoch** run.

---

## Refresher: one LSTM step, in bank language

- **c** = the balance (what it remembers). **h** = what it hands out.
- The three **gates** are sigmoids that read x_t and h_prev. Each one hands out a **FRACTION** between 0 and 1.
- The **candidate** comes from tanh and can be negative (a negative candidate is a **withdrawal**).

Order of one step:

1. **Forget gate** gives the keep FRACTION. **leftover = c_prev × keep**
2. **Candidate** (tanh).
3. **Input gate** gives a FRACTION. **note = input gate × candidate**
4. **c_t = leftover + note**
5. **Output gate** gives a FRACTION. **h_t = that FRACTION × tanh(c_t)**

The output gate is **last** because it needs c_t, and c_t does not exist until step 4 is finished. tanh squashes a *copy* of c_t, so c_t itself is never changed by the output gate.

### The label system (who produced it?)

| Label | Meaning | Examples |
|---|---|---|
| FRACTION | what a **sigmoid gate** hands out | keep, input gate, output gate |
| candidate | what **tanh** hands out | -0.9 |
| RESULT | anything **WE compute** with × or + | leftover, note, c_t, h_t |

A number being negative does not mean tanh made it. Ask who produced it.

### Today's numbers

| | c_prev | keep | candidate | input gate | leftover | note | c_t |
|---|---|---|---|---|---|---|---|
| Stress test | 2.0 | 0.8 | -0.9 | 0.3 | 1.6 | -0.27 | **1.33** (below the leftover: the note is a withdrawal) |
| Second check | 4.0 | 0.5 | 0.6 | 0.2 | 2.0 | 0.12 | **2.12** |

---

## The 99-pass loop and why it matters

```python
a = 1.0
b = 1.0
c = 1.0

for step in range(99):
    a = a * 0.5
    b = b * 0.9
    c = c * 0.99

print(a, b, c)
```

Your real output: **1.58e-30, 2.95e-05, 0.3697**.

- This is a balance with **no deposits**. `a = a * 0.5` is the same shape as **leftover = c_prev × keep**, with 0.5 playing keep.
- Keep near 1: memory survives. Keep near 0: memory is wiped out. You said this yourself.
- A plain RNN has no dial. The LSTM's forget gate **recomputes keep at every step**, and training can push it toward 1 where memory matters.

**How Python runs `a = a * 0.5`:** it works out the right side first, then stores the result in the left `a`. So `a` is 0.5 after pass 1 and 0.25 after pass 2.

**`range(n)` runs n times, and `step` goes 0 up to n-1.** `range(99)`: 99 passes, `step` last = 98. `range(10)`: 10 passes, `step` last = 9. `step` is a counter, a separate variable from the running value `a`.

---

## `nn.LSTM`: construction

```python
import torch
import torch.nn as nn

lstm_layer = nn.LSTM(input_size=6, hidden_size=5, batch_first=True)
print(lstm_layer)   # LSTM(6, 5, batch_first=True)
```

- `input_size=6`: length of the vector going in at **one** time step.
- `hidden_size=5`: slots in `h`. In the LSTM, **`c` has 5 slots too**.
- `batch_first=True`: input order is (batch, sequence length, features).
- Building the layer only creates the weights (random starting numbers). No data has flowed through yet.

## Forward pass and shapes

```python
x = torch.randn(3, 4, 6)
output, (h_n, c_n) = lstm_layer(x)
print(output.shape)   # torch.Size([3, 4, 5])
print(h_n.shape)      # torch.Size([1, 3, 5])
print(c_n.shape)      # torch.Size([1, 3, 5])
```

`nn.LSTM` returns **`(output, (h_n, c_n))`**, one more thing than `nn.RNN`.

- **`output` (3, 4, 5):** batch 3, sequence length 4, hidden 5. One `h` for every time step of every sequence.
- **`h_n`, `c_n` (1, 3, 5):** only the **final** step, so no sequence dimension. The leading 1 is the number of stacked layers (default one).
- **`c_n` = the final balance** (what it remembers). **`h_n` = the final statement handed out.** `c` never appears in `output`.
- The 5-stage step runs **once per time step**: the **4** in the shape is the sequence length, so it runs 4 times per sequence. The last **5** is `hidden_size`, a different 5.

---

## The LSTM training loop (with comments, fresh data each epoch)

```python
import torch
import torch.nn as nn

# Layer: 6 numbers in per time step; h and c each have 5 slots
lstm_layer = nn.LSTM(input_size=6, hidden_size=5, batch_first=True)

# Loss: compares one step's 5 raw class scores to one correct class index
loss_function = nn.CrossEntropyLoss()

# Optimizer: needs the layer's weights so .step() knows what to adjust
optimizer = torch.optim.SGD(lstm_layer.parameters(), lr=0.01)

num_epoch = 10

for epoch in range(num_epoch):
    # Fresh random data every epoch
    random_layer = torch.randn(1, 4, 6)   # (batch 1, 4 time steps, 6 features)
    target = torch.randint(0, 5, (4,))    # one correct class (0-4) per time step

    # Reset both memories so nothing carries over from the last epoch
    h_0 = torch.zeros(1, 1, 5)            # (layers, batch, hidden)
    c_0 = torch.zeros(1, 1, 5)

    # Clear gradients left over from the previous epoch
    optimizer.zero_grad()
    loss = 0

    # Forward pass: the 5-stage step runs once per time step (4 times)
    # output = h at every step, shape (1, 4, 5); h_n and c_n = final h and final c
    output, (h_n, c_n) = lstm_layer(random_layer, (h_0, c_0))

    # Per-time-step loss, summed into one number
    for timestep in output:                       # peels off the batch dim -> (4, 5)
        for index, step in enumerate(timestep):   # step = 5 scores, index = position
            loss += loss_function(step, target[index])

    print(loss)

    loss.backward()      # gradients of the loss for every weight
    optimizer.step()     # nudge the weights using those gradients
```

To get the **fixed-data** version you ran first, move the two data lines (`random_layer`, `target`) above the epoch loop.

### What the line `output, (h_n, c_n) = lstm_layer(random_layer, (h_0, c_0))` does

- **In:** the data (1, 4, 6), plus the starting pair `(h_0, c_0)`, each (1, 1, 5).
- **Out:** `output` (1, 4, 5), which is `h` at each of the 4 steps, plus the final `h` and the final `c`, each (1, 1, 5).
- **The loss loop uses only `output`.** `h_n` and `c_n` are unpacked but unused here.

---

## Reading your results

| Run | Losses | What it means |
|---|---|---|
| **Fixed data** (made once) | 6.6290 down to 6.5507, falling every epoch | The loop is **memorizing one fixed example** |
| **Fresh data each epoch** | 6.2695, 5.9354, 6.9213, 6.2503, 6.4226, 6.4632, 6.7021, 6.3717, 5.7965, 6.5722 (no trend) | Each epoch is a new random puzzle with no pattern, so nothing to learn |

**Sanity check:** random guessing over 5 classes costs about 1.609 per step (a log computed by a function). Four steps give about **6.44**. Your losses start near that and the fresh-data average is about 6.37. So the model behaves like an untrained one, as it should.

**On real data with real patterns,** the loss can fall even while the data changes. That is generalization, and it is what the transformer will do.

---

## Slips to watch for (all traced or corrected)

- Dropped a minus sign: -0.27 "converted" to 0.27 gave c_t 1.87. Corrected: a negative candidate is a withdrawal, so c_t = 1.33.
- Labeled by how a number looks (negative, so tanh) instead of **who produced it**.
- Said `range(99)` runs 98 times and `range(10)` runs 9 times. It runs n times.
- Mixed up the counter (`step`) and the running value (`a`).
- Put the output gate before c_t, and read "5 stages" as "runs 5 times" (the 5 in the shapes is `hidden_size`).

## Habits to tighten

1. **Predict first, then run.** You don't need to calculate. You need to say what you expect to see. It is the habit that makes shapes readable in the transformer.
2. Label every number with who produced it.
3. `range(n)`: n passes, `step` from 0 to n-1.

---

## What's next

- **Quick checks at the start of Day 145:** output gate last, `range(n)`, predict-before-run.
- **One thing to verify:** the roadmap lists Datasets, DataLoaders and data pipelines under PyTorch Fundamentals. We'll check whether it was covered before Project 3 needs batching.
- **Then the transformer architecture:** why attention (what RNNs and LSTMs can't do well), self-attention, multi-head attention, positional encoding, encoder-decoder, then modern improvements (Flash Attention, KV caching, MoE). **Project 3** builds a basic transformer from scratch.
- **Copyright-free rule:** when the paper's figures or any text data come up, check licences first or create from scratch.

You don't need the formulas memorized. Two ideas carry straight into transformers: **"weighted sum + bias, then squash"** and **"a fraction decides how much gets through."**
