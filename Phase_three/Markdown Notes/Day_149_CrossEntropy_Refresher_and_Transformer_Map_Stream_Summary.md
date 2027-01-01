# Day 149 Stream Summary: CrossEntropyLoss Refresher + Transformer Map

**Series:** AI Engineering for 365 Days | **Day:** 149 / 365 | **Date:** Saturday, October 10, 2026
**Folder:** `365-AI-Engineering/Phase_three/Python_files` | **File you worked in:** `Transformer_practice_one.py` (it holds the CrossEntropy code, not attention code)
**How it ended:** you stopped (tired). Nothing was skipped. Everything still pending is listed in section 10.

---

## 1. Categories covered

1. **Phase 3 -> PyTorch Fundamentals -> Training loops (loss function: CrossEntropyLoss).** Most of the stream. This is the Day 148 refresher you asked for.
2. **Phase 3 -> The Transformer Architecture -> Self-Attention.** The map of the whole transformer, then softmax turning raw scores into attention weights. Taught, **code not yet typed or run**.

Earlier work that reappeared: `nn.CrossEntropyLoss` and `softmax` (Day 133, `RNN_Training_Loop_One.py`, `LSTMs_practice_two.py`), `e^x` (Day 148), dot products (Day 147), VALUE x WEIGHT mix (bank sentences).

---

## 2. Code you typed (`Transformer_practice_one.py`)

```python
import torch
import torch.nn as nn

scores = torch.tensor([[2.0, 1.0, 0.1]])
target = torch.tensor([0])
loss_fn = nn.CrossEntropyLoss()

print(loss_fn(scores, target))

probability = torch.softmax(scores, dim=1)
print(probability)

print(-torch.log(probability[0,0]))
```

## 3. Your real outputs

| Run | print 1 `loss_fn(scores, target)` | print 2 `probability` | print 3 `-torch.log(probability[0,0])` |
|---|---|---|---|
| target `[0]` | `tensor(0.4170)` | `tensor([[0.6590, 0.2424, 0.0986]])` | `tensor(0.4170)` |
| target `[2]` | `tensor(2.3170)` | `tensor([[0.6590, 0.2424, 0.0986]])` | `tensor(0.4170)` |

**Why print 3 stayed 0.4170 for target `[2]`:** nothing disagreed. Print 3 has the index `0` written into it (`probability[0,0]` = example 0, **class 0**). It never followed the target. For target `[2]` it needs to look at class 2: `-ln(0.0986) = 2.317`, which is exactly what print 1 gave. **The fix is yours to trace and make (still pending).**

---

## 4. Line by line: what each line does

| Line | What it does |
|---|---|
| `import torch` / `import torch.nn as nn` | Load PyTorch and the neural-network toolbox (`nn`). |
| `scores = torch.tensor([[2.0, 1.0, 0.1]])` | Raw scores, one example, 3 classes. Shape **(1, 3)**. Not probabilities. |
| `target = torch.tensor([0])` | The correct class **index** (not one-hot). Shape **(1,)**. |
| `loss_fn = nn.CrossEntropyLoss()` | Builds the loss object. `fn` = "function". Prints nothing. |
| `print(loss_fn(scores, target))` | Runs: softmax -> pick correct class's probability -> -ln -> average over the batch (batch of 1, so itself). |
| `torch.softmax(scores, dim=1)` | `dim=1` = softmax across the 3 classes inside each row. `dim=0` would give `[[1., 1., 1.]]` (useless). |
| `probability[0,0]` | Example 0, class 0 = **0.6590** (the pick step). |
| `-torch.log(...)` | `torch.log` is ln; minus flips the negative result positive. |

**Where 0.6590, 0.2424, 0.0986 come from:**

| class | raw score | e^score | / 11.213 = probability |
|---|---|---|---|
| 0 | 2.0 | 7.389 | 0.6590 |
| 1 | 1.0 | 2.718 | 0.2424 |
| 2 | 0.1 | 1.105 | 0.0986 |
| sum | | 11.213 | 1.0000 |

---

## 5. The loss concept (it was understood but did not "click")

Three verbal angles were tried. Your feedback: *"I understand it, but it does not click."*

- **Forecaster:** only the probability given to what actually happened gets looked at. A (rain 0.50, cloudy 0.30, sun 0.20) pays 0.693 / 1.204 / 1.609. B (sun 0.90, rain 0.07, cloudy 0.03) pays -ln(0.07) = 2.659 if it rains.
- **Exam, 100 points split across 3 options:** teacher looks only at the correct one. Why not use `1 - p`? Because it barely separates bad from terrible:

| points on the right answer | p | 1 - p | **-ln(p)** |
|---|---|---|---|
| 99 | 0.99 | 0.01 | **0.01** |
| 65.9 (your first run) | 0.659 | 0.341 | **0.417** |
| 50 | 0.50 | 0.50 | **0.69** |
| 9.9 (your target-[2] run) | 0.099 | 0.901 | **2.317** |
| 1 | 0.01 | 0.99 | **4.61** |

- **The idea:** the loss is the "colder / warmer" signal the training loop follows. Nearly right costs almost nothing; confidently wrong costs more and more, with no ceiling.

**Different approach offered (not run yet):** the "turn the dial yourself" loop below. You chose to **park the loss** and move on to see the bigger picture first. The loss comes back as the training signal in Project 3.

```python
import torch
import torch.nn as nn

loss_fn = nn.CrossEntropyLoss()
target = torch.tensor([0])                       # correct answer is always class 0

for x in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]:         # x = the dial: raw score for the CORRECT class
    scores = torch.tensor([[x, 1.0, 0.1]])
    prob = torch.softmax(scores, dim=1)[0, 0].item()
    loss = loss_fn(scores, target).item()
    print(f"correct-class score {x} -> probability {prob:.4f} -> loss {loss:.4f}")
```
(`.item()` = one-number tensor to plain float; `:.4f` = 4 decimals. At x = 2.0 it must match your 0.6590 / 0.4170.)

---

## 6. Softmax: the half you had and the half you were missing

- You said: "it squashes numbers between 0 and 1." **Half right.**
- **The missing half: the outputs also ADD TO 1** (0.6590 + 0.2424 + 0.0986 = 1.0000). Order is kept (biggest score -> biggest share).
- Why attention needs that: "between 0 and 1" alone isn't enough (0.9, 0.8, 0.7 are all between 0 and 1 and don't add to 1). Weights adding to 1 are why a NEW VALUE always lands **between** the smallest and biggest VALUE.

---

## 7. The transformer map: why each piece exists

Each piece exists because the one before it left a hole. Map only; we teach one piece at a time.

1. **Self-attention (now):** RNN/LSTM pass meaning down a chain and lose it. Fix: every word looks directly at every other word.
2. **Query/key/value:** in the toy, one list per word does both jobs. Real models give each word a separate "question" version and "offer" version.
3. **Multi-head attention:** one softmax = one way of reading the sentence. "It" needs "trophy"; a verb needs its subject. Several readings in parallel.
4. **Positional encoding:** attention sees all words at once, so "dog bit man" = "man bit dog". Each word gets stamped with its position.
5. **Encoder-decoder (cross-attention):** in translation, the sentence being written must read the sentence being translated (one sequence looking at a different one).
6. **Flash Attention, KV caching, MoE:** every word looking at every word is expensive (12 words about 144 lines; 1,000 words about 1,000,000). These make it affordable.

**Project 3** combines them: a basic transformer from scratch (translate simple sentences or generate short text).

---

## 8. Softmax -> attention weights (the bank example, taught, code not yet run)

Raw scores from Day 147: river 6, sat 4, watched 2.

| word | raw score | e^score | / 465.42 = WEIGHT | VALUE | CONTRIBUTION (VALUE x WEIGHT) |
|---|---|---|---|---|---|
| river | 6 | 403.43 | **0.8668** | 1.0 | 0.8668 |
| sat | 4 | 54.60 | 0.1173 | 5.0 | 0.5865 |
| watched | 2 | 7.389 | 0.0159 | 5.0 | 0.0794 |
| sum | | 465.42 | 1.0000 | | **NEW VALUE about 1.53** |

NEW VALUE is 1.53, not the 2.6 from Day 147, because on Day 147 the weights were handed to you (0.6, 0.2, 0.2). Now the model computed them from the scores. "River" took 87% of the attention, so "bank" moved to the river end of the scale.

**Code given (you type it next stream):**

```python
import torch

raw = torch.tensor([6.0, 4.0, 2.0])      # raw scores: river, sat, watched
values = torch.tensor([1.0, 5.0, 5.0])   # VALUE of each word

weights = torch.softmax(raw, dim=0)      # raw scores -> weights that add to 1
print(weights)
print(weights.sum())

contributions = weights * values         # VALUE x WEIGHT, position by position
print(contributions)
print(contributions.sum())               # NEW VALUE of "bank"
```

Expected: about `[0.8668, 0.1173, 0.0159]`, sum about 1.0, `[0.8668, 0.5865, 0.0794]`, final sum about 1.5327. (`dim=0` because a plain list of 3 has only one direction; the earlier (1, 3) shape needed `dim=1`.)

---

## 9. Corrections and habits to watch

- **Ran before predicting (twice today).** For target `[2]` you had grounding (0.0986 is tiny, so the loss must be bigger). Predict first.
- **Print 3 "mismatch" was a stale index, not a disagreement.** Trace it yourself.
- **Softmax summary missed "adds to 1".**
- **Good instincts today:** you asked what `fn` means, asked for a different approach when it wasn't clicking, asked what the topic is called, and chose to see the bigger picture of when and why each transformer piece is used. Those are the right moves.

---

## 10. Pending (nothing lost, all parked by your choice or the end of stream)

1. Trace and fix `probability[0,0]` so print 3 matches print 1 for target `[2]`.
2. Prediction for scores `[[0.5, 3.0, 1.0]]`: biggest probability? loss for target `[1]` small or large? target `[0]` bigger or smaller than target `[1]`?
3. Optional: run the dial loop (section 5).
4. Type and run the bank softmax code (section 8). Predict first: which word gets the biggest weight; NEW VALUE nearer 1.0 or 5.0.
5. Still never confirmed typed/run: `Self_attention_one.py` (Day 147), including your own-words explanation of `torch.dot(bank, river)`.
6. Day 148 leftover: own-words explanation of `loss_fn(scores, target)`; which syntax lines were unclear.
7. Day 146 carry-overs, only if you want them: the "the" VALUE 2.0 / weight 0.7 question, Version 1 vs Version 2 batch differences, epoch wrapper and when the shuffle happens.
8. Dataset class (`__len__`, `__getitem__`): ask first whether you know them.

## 11. Day 150 plan

1. Motivating opener; wait for exactly "SENSEII, I'm live!!"; stream-safety flag first (your terminal prompt shows your Windows user-folder path).
2. Short recap: the 6-piece map, softmax = between 0 and 1 AND adds to 1, loss one line.
3. **Fresh hour, hardest first:** category Phase 3 -> The Transformer Architecture -> Self-Attention, one idea: softmax turns raw scores 6, 4, 2 into weights that add to 1. You predict, type the section 8 code, run it, send code + real output.
4. Then `Self_attention_one.py`. Then query/key/value, one piece at a time.
5. The loss dial loop and the `probability[0,0]` fix: your call whether to pick them back up.

## 12. Resources used today

Only hand-invented toy numbers (score lists, bank word lists, forecaster and exam examples), calculator arithmetic and random-free tensors. Nothing copyrighted, nothing from the 2017 paper. No credentials or secrets appeared. The only on-screen flag: the terminal prompt shows your Windows user-folder path.
