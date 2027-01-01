# Day 148 Stream Summary: Why Transformers + CrossEntropyLoss Refresher

**Series:** AI Engineering for 365 Days
**Category:** Phase 3 -> The Transformer Architecture -> Self-Attention (plus a refresher in PyTorch Fundamentals -> Training loops, loss)
**Status at end:** stopped by VivUniverse's request. Next stream: **Day 149**.
**Copyright:** everything used today was hand-invented toy numbers and analogies. Nothing from the paper, no datasets.

---

## 1. What happened, in order

1. Opened with a stream-safety flag (Windows user-folder path in the terminal and tracebacks). No credentials involved.
2. Trigger phrase "SENSEII, I'm live!!" accepted. Short recap of Day 147 (bank example, dot product, raw scores 6, 4, 2).
3. VivUniverse said the transformer concept was **not clicking**. Rebuilt from the PROBLEM instead of the machinery (trophy example, section 2).
4. He asked: **how does an LSTM differ from a transformer, since LSTMs don't lose memory as badly?** (section 3).
5. He restated points 2 and 3 in his own words. Two corrections were needed (section 4).
6. He asked **why learn RNN/LSTM at all** (section 5).
7. Softmax-to-weights was about to start. He said he knows softmax well but wanted a **CrossEntropyLoss refresher** (section 6).
8. He asked **what e does** in softmax (section 7).
9. Stopped by his request. The code from sections 6-7 was **given, not yet typed or run**.

---

## 2. The trophy example (the explanation that landed)

Sentence: "The trophy didn't fit in the suitcase because **it** was too big."
Word 2 = trophy, word 9 = it. To understand "it", word 2's information must reach word 9.

- **RNN:** 7 handoffs (2->3, ..., 8->9). If each handoff keeps 80%: 0.8^7 = **0.21**. Only about 21% of "trophy" survives. Same multiply-by-less-than-1 effect as vanishing gradients.
- **Transformer:** word 9 gets a **direct line to every other word at once**. No chain, so "trophy" arrives at 100%.
- Word 9 chooses how loud each line is. These are the **weights** (add to 1). Toy table (handed to him, not computed):

| "it" listens to | Weight |
|---|---|
| trophy | 0.55 |
| suitcase | 0.30 |
| fit | 0.10 |
| all others combined | 0.05 |
| **Total** | **1.00** |

- Then the weighted mix he already knows: weight x VALUE, summed = NEW VALUE for "it" (mostly "trophy").

**One line:** an RNN passes meaning down a chain and loses it on the way. A transformer lets every word look directly at every other word and choose how much to listen to each.

The model must COMPUTE those weights. That is the dot product + softmax work, still to come.

---

## 3. LSTM vs transformer (his question)

Not "LSTM forgets, transformer doesn't." An LSTM loses much less than an RNN, but it works in a way that limits it.

| | Handoffs (word 2 -> 9) | Survives | If 100 words apart |
|---|---|---|---|
| RNN (0.8 per step) | 7 | 0.8^7 = **0.21** | 0.8^100 = about 0.0000000002 |
| LSTM (0.95 per step) | 7 | 0.95^7 = **0.70** | 0.95^100 = about 0.006 |
| Transformer | 1 | **1.00** | **1.00** |

1. **The route is still a chain.** The LSTM cell state (`c_n`) runs word by word, and each forget gate multiplies the old memory by a number. It decays with distance.
2. **The LSTM must decide what to keep BEFORE it knows what will be needed.** At word 2 it can't know word 9 will ask about the trophy. A transformer decides when the question arrives.
3. **The LSTM's memory is a fixed-size list** (`hidden_size` numbers hold the whole sentence so far). In a transformer, every word keeps its own list.

**Practical reason:** an RNN/LSTM loop goes one time step at a time, so the GPU can't work on steps together. A transformer handles all words at once, so training is much faster on the same hardware.

**Honest cost:** every word looks at every word. 12 words = about 144 lines. 1,000 words = about 1,000,000. This is why Flash Attention and KV caching are on the roadmap.

---

## 4. Two corrections to his restatements

- **"A transformer waits, so it uses less GPU power" is wrong.** "Waits" means the CHOICE of what to look at is made later. Total work does not shrink and grows much faster with length (every word x every word). The transformer wins on **time** (parallel), not on work. It also needs more GPU memory.
- **"Transformers can store as much as they want" is half right.** Yes, no single small box, and one list per word. But each word's list has a fixed length, **d_model** (a number you choose, like embedding size). What grows is the NUMBER of lists. Limits: GPU memory and maximum sentence length. This pile of per-word lists comes back with KV caching.

---

## 5. Why learn RNN/LSTM if transformers are better?

1. The 0.8^7 vs 0.95^7 tables only mean something because he knows hidden state and vanishing gradients. The transformer is a fix for specific RNN problems.
2. Transformers lost something RNNs got free: **word order**. "Dog bit man" and "man bit dog" look the same to attention. **Positional encoding** (later) fixes this.
3. Project 3 reuses the training loop, embeddings, softmax + CrossEntropyLoss, and shape-tracking from the RNN files.
4. "Much better" needs care: transformers win on big language tasks. As far as I know, recurrent-style models are still researched because attention's cost explodes on very long inputs, and LSTMs are still fine for small jobs.

---

## 6. CrossEntropyLoss refresher (Day 133 revisited)

**Plain words:** it grades a classifier with one question: **how much probability did the model give the CORRECT answer?**

Per example:
1. **Softmax** on the raw scores -> probabilities adding to 1.
2. **Pick** the probability of the correct class only.
3. **-ln** of it. p = 1.0 -> loss 0. Smaller p -> bigger loss.

Then, for a batch, **average the per-example losses** (last step).

**EXAMPLE ONLY:** raw scores [2.0, 1.0, 0.1], correct class = index 0.

| Step | Class 0 | Class 1 | Class 2 |
|---|---|---|---|
| raw score | 2.0 | 1.0 | 0.1 |
| e^score | 7.389 | 2.718 | 1.105 (sum 11.213) |
| softmax probability | **0.659** | 0.242 | 0.099 |

- Correct class 0: loss = -ln(0.659) = **0.417**. If correct class were 2: -ln(0.099) = **2.317**.
- -ln punishes confident wrong answers: p = 0.99 -> 0.01, p = 0.5 -> 0.69, p = 0.1 -> 2.30, p = 0.01 -> 4.61.

**His restatement and the correction:** he said CrossEntropyLoss averages the numbers and squashes the average. Correct order: softmax runs on each example's raw scores (not on an average), then pick, then -ln, then average the losses at the end. The loss is NOT squashed between 0 and 1 (0.417, 2.317, 4.61 ...).

**Formal phrasing (mapped word by word):** "Cross-entropy loss is the negative log-likelihood of the true class under the softmax distribution over the logits."
- logits = raw scores | softmax distribution = the `probs` row | true class = `target` | likelihood = probability of that class | negative log = -ln(p)

**Traps:**
- `nn.CrossEntropyLoss` applies softmax itself. Feed it raw scores. Adding your own softmax first = softmax twice, wrong loss, no error.
- `target` is a class **index** with shape (batch,), not a one-hot list.

**Code given (NOT yet typed or run):**

```python
import torch
import torch.nn as nn

scores = torch.tensor([[2.0, 1.0, 0.1]])  # shape (1, 3): 1 example, 3 classes
target = torch.tensor([0])                # index of the correct class

loss_fn = nn.CrossEntropyLoss()
print(loss_fn(scores, target))            # expected: tensor(0.4170)

probs = torch.softmax(scores, dim=1)
print(probs)                              # expected: tensor([[0.6590, 0.2424, 0.0986]])
print(-torch.log(probs[0, 0]))            # expected: tensor(0.4170)
```

Line notes: double brackets = outer [] is the batch, inner [] is one example; `dim=1` = softmax across the 3 classes within each row; `probs[0, 0]` = row 0 (the example), column 0 (the correct class); `torch.log` is ln.

---

## 7. What e does in softmax (his question)

Problem: splitting a prize pot by raw scores [3, -1, 0] with plain division by the total (2) gives 150%, -50%, 0. Raw scores can be negative, so every score must become positive first.

**e is a fixed number, about 2.718** (like pi is about 3.14). e^x = 2.718 multiplied by itself x times. e^2 = 7.389, e^1 = 2.718, e^0 = 1, e^-1 = 1 / 2.718 = 0.368.

| | A | B | C |
|---|---|---|---|
| raw score | 3 | -1 | 0 |
| e^score | 20.09 | 0.368 | 1.000 (sum 21.45) |
| share = e^score / sum | **0.936** | 0.017 | 0.047 (sum 1.000) |

e^x does three jobs: (1) always positive, (2) keeps the order, (3) rewards the leader (each +1 in score multiplies the result by 2.718).

**Formal phrasing:** "Softmax exponentiates each logit, then normalizes by the sum of the exponentials." exponentiate = e^score | logit = raw score | normalize by the sum = divide by the total so it adds to 1.

---

## 8. Pending (not received this stream)

1. **Prediction (one line):** will `target = torch.tensor([2])` give a bigger or smaller loss than 0.4170, and why? (Use the table in section 6.)
2. Type and run the section 6 code. Send code + real output. Explain in his own words what happens inside `loss_fn(scores, target)`.
3. Tell me which syntax lines are still unclear (he said he "did not understand the syntax part fully").
4. `Self_attention_one.py` (Day 147): still not confirmed typed or run.
5. Day 146 carry-overs remain parked by his choice.

## 9. Next stream (Day 149) plan

Short recap -> pending prediction -> run the CrossEntropy code (it previews `torch.softmax(..., dim=)`) -> **ONE new idea:** softmax turns the bank raw scores 6, 4, 2 into attention weights that add to 1 -> weights x VALUE, add -> then run `Self_attention_one.py`. Query/key/value only after that lands.
