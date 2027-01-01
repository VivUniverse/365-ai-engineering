# Day 147 Stream Summary: Self-Attention, Where the Weights Come From

**Series:** AI Engineering for 365 Days
**Category:** Phase 3 → The Transformer Architecture → Self-Attention
**Suggested stream title:** Self-Attention: Where the Weights Come From (Day 147/365) | AI Engineering for 365 Days [Horizontal Stream]

---

## What happened this stream

1. **Opener:** trigger phrase confirmed, stream-safety flag given (terminal prompt and tracebacks show the Windows user-folder path), 3-line recap given, Day 146 open items 1-3 posed.
2. **You paused the open items** and said the transformer material was not sticking. You asked for a real-world example and for no questions from me while teaching a concept. Honored. The movie-friends example was dropped.
3. **Real-world example: the word "bank".** Same word, two sentences ("sat on the bank and watched the river" vs "walked to the bank and withdrew cash"). The neighbors decide the meaning.
4. **Where the relevance scores come from.** Relevance = how much two lists of numbers match = the dot product.
5. **You asked for syntax + explanation + outputs** and asked why it is called *self*-attention. Both answered.
6. **First attention code** (`Self_attention_one.py`) given. You asked where `bank` came from in the loop snippet. Answered.
7. **Stopped by your request.**

---

## The concepts

### Self-attention, in plain language
Every word looks at the other words in **its own sentence**, decides how much each one matters, and rebuilds its own meaning from them.

### Why "SELF"?
- **Self-attention:** the word asking and the words being looked at come from the **same sequence**.
- **Cross-attention:** a word in one sequence (e.g. French being written) looks at a **different** sequence (the English sentence). Comes later, under encoder-decoder.

### The "bank" tables (toy numbers)
VALUE = a "money-ness" score from 0 (river meaning) to 10 (money meaning). "Bank" alone = 5.0.

**Sentence 1**

| word | VALUE | WEIGHT | CONTRIBUTION |
|---|---|---|---|
| river | 1.0 | 0.6 | 0.6 |
| sat | 5.0 | 0.2 | 1.0 |
| watched | 5.0 | 0.2 | 1.0 |

NEW VALUE of "bank" = **2.6** (near the river end)

**Sentence 2**

| word | VALUE | WEIGHT | CONTRIBUTION |
|---|---|---|---|
| withdrew | 9.0 | 0.5 | 4.5 |
| cash | 10.0 | 0.3 | 3.0 |
| walked | 5.0 | 0.2 | 1.0 |

NEW VALUE of "bank" = **8.5** (near the money end)

Same word, same starting 5.0, two answers. Weights in each table add to 1, and each NEW VALUE lands inside that table's VALUE range.

### Dot product (from zero)
Multiply the numbers in matching positions, then add the results.

Toy word lists, `[water-ness, money-ness]`: bank = [2, 2], river = [3, 0], sat = [1, 1], watched = [1, 0].

| pair | calculation | raw score |
|---|---|---|
| bank · river | (2×3) + (2×0) | **6** |
| bank · sat | (2×1) + (2×1) | **4** |
| bank · watched | (2×1) + (2×0) | **2** |

Sentence 2 neighbors: withdrew = [0, 2], cash = [0, 3], walked = [1, 0]

| pair | calculation | raw score |
|---|---|---|
| bank · cash | (2×0) + (2×3) | **6** |
| bank · withdrew | (2×0) + (2×2) | **4** |
| bank · walked | (2×1) + (2×0) | **2** |

"Bank" is the same list in both sentences. **The neighbors changed, so the scores changed.**

### The attention pipeline so far
1. Each word is a list of numbers (embedding).
2. Dot product between "bank" and every other word gives one **raw score** each. *(done today)*
3. Raw scores are not weights yet (they don't add up to 1). **Softmax** (Day 133) turns them into weights. *(next)*
4. Weights × VALUE, then add: the weighted mix. *(Day 145-146)*

**Simplification flag:** real transformers reshape each word into a "query" and a "key" before the dot product. Not taught yet.

### Formal phrasing, mapped word by word

> "Self-attention computes, for each token, a weighted combination of all token representations in the same sequence, producing a context-aware representation."

| formal phrase | in our example |
|---|---|
| each token | each word ("bank") |
| weighted combination | VALUE × WEIGHT, then add up |
| all token representations | the VALUEs of river, sat, watched |
| in the same sequence | the same sentence (the "self") |
| context-aware representation | NEW VALUE: 2.6 or 8.5 |

> "Attention scores are computed as dot products between token vectors, measuring their similarity."

| formal phrase | in our example |
|---|---|
| attention scores | the 6, 4, 2 |
| computed as dot products | multiply matching positions, then add |
| between token vectors | bank's list and each neighbor's list |
| measuring their similarity | bigger score = lists match more |

---

## The code: `Self_attention_one.py`
Location: `Phase_three/Python_files/`

```python
import torch

bank = torch.tensor([2.0, 2.0])
river = torch.tensor([3.0, 0.0])
sat = torch.tensor([1.0, 1.0])
watched = torch.tensor([1.0, 0.0])

# Version 1
print(torch.dot(bank, river))
print(torch.dot(bank, sat))
print(torch.dot(bank, watched))

# Version 2
neighbors = {"river": river, "sat": sat, "watched": watched}

for name, vec in neighbors.items():
    print(name, torch.dot(bank, vec).item())
```

**Expected output** (my hand arithmetic; your real output is what counts):

```
tensor(6.)
tensor(4.)
tensor(2.)
river 6.0
sat 4.0
watched 2.0
```

**New syntax**
- `torch.dot(a, b)`: dot product of two same-length 1D tensors. Aligns by position, multiplies position by position, adds, returns a one-number tensor (`tensor(6.)`; the `.` means float).
- `.item()`: pulls the plain Python number out of a one-number tensor (`6.0`).

**Answer to your question, "where did `bank` come from?"** From the first part of the same file (`bank = torch.tensor([2.0, 2.0])`). Python runs top to bottom, so names defined above stay available below. The loop snippet only works with the four tensor lines above it. Otherwise: `NameError`.

---

## NOT done / still open
- You have **not yet run** `Self_attention_one.py` and sent me your real output.
- Your own-words explanation of what happens inside `torch.dot(bank, river)`: not given yet.
- **Day 146 open items (parked by your choice, unanswered):**
  1. "3.4 sits near the ___ end of 2.0 to 8.0 because ___."
  2. Two visible differences between a Version 1 batch (plain list, ints) and a Version 2 batch (tensor, floats).
  3. The epoch-wrapper run over `loader` (3 epochs), with a prediction first.
- **Not yet taught:** softmax-to-weights step in attention, query/key/value, multi-head attention, positional encoding, encoder-decoder, modern improvements (Flash Attention, KV caching, MoE), and the `Dataset` class.

## Next stream (Day 148)
1. Recap. Rebuilding the "bank" picture with real numbers if it is still vague.
2. Run `Self_attention_one.py`, send code and real output, give the own-words explanation.
3. Softmax step: raw scores 6, 4, 2 become weights that add to 1.
4. Then the weighted mix with those weights, completing one full self-attention step on the "bank" numbers.
