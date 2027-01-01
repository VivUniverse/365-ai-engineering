# Day 146 — Stream Summary

**AI Engineering for 365 Days** | Phase 3: Deep Learning & Neural Architectures

**What happened today:** finished the Day 145 attention check, then took a gap-fill detour into PyTorch DataLoaders (first working DataLoader code). Stopped because tired (respected, not a skip). A concept-plus-small-code day.

---

## 1. Categories visited

You asked for category switches to be announced, with earlier work flagged where it reappears.

| Category | Status at end of stream |
|---|---|
| Phase 3 → The Transformer Architecture → self-attention | Paused. Attention check finished. "Where do the weights come from" NOT yet taught |
| Phase 3 → PyTorch Fundamentals → Datasets & DataLoaders | Started. This is a gap-fill: the roadmap lists it before MLPs/CNNs/RNNs and it was never covered until today. DataLoader idea taught and run. Dataset NOT yet taught |

**Earlier work reused inside the DataLoader category:** tensors (`Tensors.py`), the batch dimension (first number of your `(5,6,4)` and `(3,4,6)` shapes), `for epoch in range(...)` and `enumerate` (`RNN_Training_Loop_One.py`), `torch.randn` / `torch.randint` toy data.

---

## 2. Attention check: "the dog ran"

| word | VALUE | WEIGHT | CONTRIBUTION (value × weight) |
|---|---|---|---|
| the | 2.0 | 0.7 | 1.4 |
| dog | 8.0 | 0.2 | 1.6 |
| ran | 4.0 | 0.1 | 0.4 |

NEW VALUE = 1.4 + 1.6 + 0.4 = **3.4**

**Label set (keep these straight):**
- VALUE = what a word offers
- WEIGHT = ATTENTION WEIGHT = how much "it" listens. The column that adds up to 1 (0.7 + 0.2 + 0.1 = 1.0)
- CONTRIBUTION = value × weight (this is NOT the attention)
- NEW VALUE = the sum of the contributions

**Reasoning to read:**
- Any mix lands between the smallest and biggest VALUE: between 2.0 ("the") and 8.0 ("dog").
- The heaviest WEIGHT is "the" (0.7) and its VALUE is 2.0, so the result is pulled toward 2.0. That is why 3.4 sits near the low end of 2.0 to 8.0.
- Your sharp observation (true): the biggest CONTRIBUTION (dog, 1.6) is not the heaviest weight ("the", 0.7).

**What you got right:** all three contributions, the sum 3.4, the range 2.0 to 8.0, "the" has the heaviest weight (once you named the column first), and the weight column adds to 1.

**Slips traced:**
- VALUE/WEIGHT column swap, 4th time. The fix: say the column name BEFORE reading a number from it.
- Called the contributions (1.4 / 1.6 / 0.4) "attention".
- Attached "ran" to 8.0 (a typo, you meant "dog").
- Said attention and weight "are not similar". They are the same thing. The contribution is the different one.

**Still owed (next stream, one sentence, your own words):** "the" has VALUE ___, so 3.4 sits near the ___ end of 2.0 to 8.0 because ___.

---

## 3. DataLoader: the idea

**Plain language.** Every training loop so far fed ONE fixed tensor each epoch. Real data is thousands of examples. You can't push all of it through at once (memory), and one at a time is slow and noisy. So you feed **batches**: small groups, with one forward → loss → backward → step per batch. A **DataLoader** takes your pile of examples, **shuffles** it fresh each epoch, and hands it out `batch_size` examples at a time.

**EXAMPLE ONLY:** pile = [10, 20, 30, 40, 50, 60], `batch_size = 2` → 3 batches per epoch, for example [30, 60], [10, 50], [20, 40]. Next epoch gives a different shuffle.

**Formal phrasing, mapped onto what you built:**
*A DataLoader wraps a dataset and yields shuffled mini-batches of size `batch_size` on each iteration.*
- wraps a dataset = takes your pile of examples
- yields = hands out one group each time the `for` loop asks
- mini-batch of size `batch_size` = the groups of 2
- shuffled = `shuffle=True`

**Second formal line:** `random.shuffle` mutates the list in place and returns `None`.
- mutates = changes the original list
- in place = the same list, not a copy
- returns `None` = hands nothing back

---

## 4. Your working file: `DataLoader_practice_one.py`
(Phase_three/Python_files)

```python
import random
import torch
from torch.utils.data import DataLoader

print("VERSION 1")
examples = [10, 20, 30, 40, 50, 60]
batch_size = 2

random.shuffle(examples)

for start in range(0, len(examples), batch_size):
    batch = examples[start:start + batch_size]
    print(batch)

print("VERSION 2")
examples = torch.tensor([10., 20., 30., 40., 50., 60.])
loader = DataLoader(examples, batch_size=2, shuffle=True)

for batch in loader:
    print(batch)
```

**What your real output showed (run twice):**
- 3 batches of 2 in both versions
- all six numbers exactly once per run (shuffle only reorders, it never adds or loses examples)
- the order changed between runs
- Version 1 and Version 2 differ inside one run because each shuffle is independent
- Version 1 prints plain lists, Version 2 prints `tensor([...])`

---

## 5. Bugs you found yourself

1. `examples = random.shuffle(examples)` → `examples` became `None` → `TypeError: object of type 'NoneType' has no len()`. You traced it to the reassignment. Removing the `examples =` part fixed it, and the shuffle still worked because it changes the list itself.
2. `examples[start:start + batch]` instead of `start + batch_size`. You caught this one with no hint from me.

(Light touch: the first run used the filename `DataLoaders_practice_one.py` with an extra "s", so the file wasn't found.)

**Note:** Version 1 shuffles ONCE, before the loop. A DataLoader with `shuffle=True` reshuffles each time a new `for batch in loader` loop starts, which means once per epoch. You haven't run that yet (see open items).

---

## 6. Open items

1. The attention sentence (Section 2), still owed.
2. Name the two visible differences between a Version 1 batch and a Version 2 batch in your output.
3. Epoch wrapper, not run yet. Put this under your `loader` line and run it:
   ```python
   for epoch in range(3):
       print("epoch", epoch)
       for batch in loader:
           print(batch)
   ```
   Then say in one sentence what it shows about WHEN the shuffle happens.
4. Dropped unless you want it: what values `start` takes across the Version 1 loop, and which slice the 2nd pass cuts out.
5. **Dataset** (pairing each example with its answer) is not taught yet. Ask first whether you know `__len__` / `__getitem__`.
6. Where attention weights come from (similarity scores, softmax, query/key/value) is not taught yet.

---

## 7. Plan for Day 147

1. Motivating opener, exact trigger, stream-safety flag (your terminal prompt and tracebacks show your Windows user-folder path).
2. Quick recap, then the open checks above, short.
3. Hardest new content while you're fresh: where attention weights come from. First verify dot products and softmax.
4. Dataset as a hands-on typing rep after that.
