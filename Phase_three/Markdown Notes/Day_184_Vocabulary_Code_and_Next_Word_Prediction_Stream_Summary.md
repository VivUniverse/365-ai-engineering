# Day 184: Vocabulary Code and Next-Word Prediction (Stream Summary)

**AI Engineering for 365 Days | Phase 3 → Project 3 (GENERATE) → Step 1 (CLOSED) → Step 2 Part A (CLOSED)**

All text and numbers in Project 3 are hand-invented toy examples. No copyrighted material was used.

---

## 1. Where Project 3 stands

| # | Step | Status after Day 184 |
|---|---|---|
| 1 | Toy text and vocabulary | **CLOSED** (decode in code + round-trip test moved to Step 7) |
| 2 | Dataset class: input words and the same text shifted by one word | IN PROGRESS: Part A CLOSED, Part B (the shift) next |
| 3 | Embedding + positional encoding | not started |
| 4 | ONE block in code: masked attention, add back + layer norm, feed-forward, add back + layer norm | not started |
| 5 | Stack the blocks + output layer scoring every word | not started |
| 6 | Training loop: forward, loss, backward, optimizer step | not started |
| 7 | Generate text one word at a time and check it (now also: decode in code + round-trip test) | not started |

**Count: 7 steps, 1 closed, 6 remaining.**

---

## 2. Step 1, Part C: the vocabulary code (typed and run)

File: `Phase_three/Python_files/Vocab_Practice_One.py`

```python
sentences = ["the cat sleeps", "the dog runs", "the frog jumps", "the bird sings"]

vocab = {}

for sentence in sentences:
    for word in sentence.split():
        if word not in vocab:
            vocab[word] = len(vocab)

print(vocab)
print(len(vocab))


def encode(sentence):
    ids = []
    for word in sentence.split():
        ids.append(vocab[word])
    return ids


print(encode("the bird runs"))
```

You typed it with two changes (fine): the variable `IDs` instead of `ids`, and `encode("the cat sings")` instead of `encode("the bird runs")`.

| print | your prediction | real output |
|---|---|---|
| `print(vocab)` | the whole dict, every word with its number | `{'the': 0, 'cat': 1, 'sleeps': 2, 'dog': 3, 'runs': 4, 'frog': 5, 'jumps': 6, 'bird': 7, 'sings': 8}` |
| `print(len(vocab))` | 9 (duplicates like "the" are not counted) | `9` |
| `print(encode("the cat sings"))` | `[0, 1, 8]` | `[0, 1, 8]` |

Prediction and output matched. For the assigned sentence, `encode("the bird runs")` would give `[0, 7, 4]`.

Free label note: the dictionary's values are **IDs** (the word's number). "Index" means a position in a list.

---

## 3. The lesson of the day: what `if word not in vocab` actually protects

**First answer (wrong piece):** "Without the `if` we would have duplicates in the dict."
**Corrected:** a dict can NEVER hold the same key twice. Writing to a key that already exists **replaces its old value**. So there are no duplicates. The damage is that IDs get overwritten after they were handed out.

Your "Ohh wait, so the value gets updated?" is the moment it landed.

What would happen with the `if` deleted (state: `vocab = {'the': 0, 'cat': 1, 'sleeps': 2}`, `len(vocab)` is 3):

| step | `'the'` | `'cat'` | `'sleeps'` | `len(vocab)` |
|---|---|---|---|---|
| before | 0 | 1 | 2 | 3 |
| `vocab['the'] = len(vocab)` | **3** | 1 | 2 | still 3 |
| then `vocab['dog'] = len(vocab)` | 3 | 1 | 2 | now 4, and `'dog'` is also **3** |

- `'the'` and `'dog'` would now share ID 3, so decoding 3 cannot tell which word you meant.
- Sentence 1, encoded earlier as `[0, 1, 2]`, would now encode as `[3, 1, 2]`: the old IDs point at the wrong rows.
- The ID is the row number handed to `nn.Embedding` (Step 3), so a changing ID silently breaks everything downstream.

**Reusable TEST:** when a line looks optional, ask "what output breaks if I delete it?"

**Is tracing crucial?** No. Tracing is a TEST tool for when a reason is thin or you are unsure. You skipped the written trace because the logic had landed; noted, not chased.

### Formal phrasing, mapped word by word

> "A vocabulary maps each unique token to a unique integer ID."

| phrase | in your code |
|---|---|
| each unique token | each DIFFERENT word, the dict key |
| unique integer ID | `len(vocab)` at the moment the word is first seen, never reassigned |
| maps | the dict itself |

The `if` is the line that keeps the ID unique and stable.

---

## 4. Step 2, Part A: next-word prediction (taught from scratch)

You said you needed this taught from scratch.

**The problem:** to teach the writer [the decoder, which sees only already-written words] we need practice questions where we KNOW the right answer. Take "the cat sleeps":

| the writer is shown | correct next word | in IDs |
|---|---|---|
| the | cat | `[0]` → 1 |
| the cat | sleeps | `[0, 1]` → 2 |

**The text IS the answer key.** Nobody labels anything by hand. We hide the next word and check whether the model guesses it.

**The name:** **next-word prediction**: the model is shown the words so far and must guess the one that comes next.

**For chat:** "Show the model some words, ask for the next one, and the text itself holds the right answer."

**Your answers:**
- "the frog" = `[0, 5]`, next word = jumps = 6. Right.
- The model is shown `[0, 5]` and the `6` is hidden until it guesses. Right. Part A CLOSED.

---

## 5. Side question 1: does the model have access to the whole dictionary?

**No.** The dictionary (`vocab`) lives in OUR code. It is our translator before the model (words → IDs) and after it (IDs → words). The model only sees numbers.

| | has the word → ID dictionary? | what it sees |
|---|---|---|
| our code | YES | words and IDs |
| the model | NO | only IDs, like `[0, 5]` |

The one fact the model gets from the vocabulary is its **size, 9**. That sets how many rows `nn.Embedding` has (Step 3) and how many words the output layer scores (Step 5). It learns that ID 6 tends to follow `[0, 5]` from training (Step 6), not from a lookup.

**TEST:** "Is this a number in its input, or something only my code holds?"

**For chat:** "The dictionary is our translator. The model only sees numbers."

---

## 6. Side question 2: does it guess using an MLP with the training loop?

Mostly yes, with one correction.

- **YES to the learning part:** forward pass, loss, backward pass, optimizer step is exactly how this model learns. Same loop as your MLP and RNN work.
- **Correction on the guessing part:** the guess is made by the transformer blocks (masked attention + feed-forward + output layer), not a plain MLP. A plain MLP treats each word on its own, but the writer needs word 5 ("frog") to LOOK BACK at word 0 ("the"). The feed-forward layer you closed IS a small MLP, used INSIDE each block.

| piece | what it does | where we build it |
|---|---|---|
| the guess (forward pass) | masked attention + feed-forward (a small MLP) + output layer scoring all 9 words | Steps 4-5 |
| compare the guess with the hidden 6 | loss | Step 6 |
| nudge the weights | backward pass + optimizer step | Step 6 |

**For chat:** "The transformer makes the guess. The same training loop from the MLP teaches it."

---

## 7. Free notes (no chase)

- "Multilayer perceptions": the word is **perceptron** (label slip).
- You described the printed dict in words instead of writing it exactly as Python prints it; fine here, since the real output matched.
- You said the answer to "the frog → ?" was easy as a human and that you found it in the question. That is the point: the text holds the answer. The model sees only `[0, 5]`, and the 6 is hidden until after its guess.

---

## 8. Pending (unanswered, re-posted fresh next stream)

For the sentence "the frog jumps", the model is shown `[0, 5]` and the hidden answer is 6. Using the four steps of the training loop (forward pass, loss, backward pass, optimizer step):

1. Which step produces the model's guess?
2. Which step compares that guess with the hidden 6?

(You stopped tired; no penalty.)

---

## 9. Numbers to keep

| thing | value |
|---|---|
| vocabulary | the 0, cat 1, sleeps 2, dog 3, runs 4, frog 5, jumps 6, bird 7, sings 8 |
| size | 9 |
| `encode("the cat sings")` | `[0, 1, 8]` |
| `encode("the bird runs")` | `[0, 7, 4]` |
| next-word pairs | `[0]` → 1, `[0, 1]` → 2, `[0, 5]` → 6 |

---

## 10. Next stream (Day 185)

1. Recap with numbers on screen, and the pending question above.
2. **Step 2, Part B:** the SAME text shifted by one word makes the input and the target. Then the Dataset class (`__len__` and `__getitem__`) returning (input, target) tensors, and the DataLoader from Day 146.
3. Remaining after Step 2: Steps 3-7.
