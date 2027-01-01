# Day 185: Project 3 (generate): training-loop roles, the shift, slicing, and the Dataset class

**Series:** AI Engineering for 365 Days
**Category:** Phase 3 -> Project 3 (generate) -> Step 2 (Dataset class)
**End-of-stream status:** Step 2 Parts A, B, C CLOSED. Part D (DataLoader) taught and assigned, NOT yet run.
**Project 3 count:** 7 steps total, 1 closed, 6 remaining (Step 2 is in progress and nearly done).
**Copyright:** everything today was hand-invented toy text and plain code. Nothing from outside sources.
**Stream safety:** no credentials, tokens or private files appeared.

---

## Numbers from earlier days (kept on screen)

Vocabulary (size 9): the 0, cat 1, sleeps 2, dog 3, runs 4, frog 5, jumps 6, bird 7, sings 8

| Sentence | IDs |
|---|---|
| the cat sleeps | [0, 1, 2] |
| the dog runs | [0, 3, 4] |
| the frog jumps | [0, 5, 6] |
| the bird sings | [0, 7, 8] |

---

## 1. Part A leftover: the four steps of the training loop

**Question:** for "the frog jumps" (model shown [0, 5], hidden answer 6), which loop step produces the guess, and which step compares the guess with the hidden 6?

**What happened:**
- Which step produces the guess: **forward pass**. RIGHT. His reason blended the loss into the forward pass ("we get a loss which is the error"). The forward pass stops at the guess; the loss is its own step.
- Which step compares: first said the **backward pass** (true description of its direction, but direction is not what it compares), then the **optimizer** (true description of the nudge, but the nudge happens after the comparison). Same blending slip twice.
- Fix: the loop rebuilt with real numbers and a reusable IN/OUT TEST.

**Worked example (EXAMPLE ONLY):** weight w = 2, input 3, target 10, learning rate (nudge size) 0.05

| # | Step | What it does | Numbers |
|---|---|---|---|
| 1 | Forward pass | produces the guess | 2 x 3 = **6** |
| 2 | Loss | guess + target in, ONE error number out | (6 - 10)^2 = **16** |
| 3 | Backward pass | works out the gradient (which way to turn w, how hard) | 2 x (6 - 10) x 3 = **-24** |
| 4 | Optimizer step | changes w | 2 - 0.05 x (-24) = **3.2** |

Run again with w = 3.2: guess 9.6, loss (9.6 - 10)^2 = **0.16**. The error fell from 16 to 0.16.

**Reusable TEST:** ask what goes IN and what comes OUT of the step.
- guess + target in, ONE error number out = **loss**
- gradient in, new weights out = **optimizer**

**New-number check:** guess 4, target 11, printed error 49. Answer: the **loss step**, and the two things in were **the guess and the target**. RIGHT, both parts.

**Formal phrasing:**

| Formal words | Plain version |
|---|---|
| loss function | the loss step |
| measures | puts out ONE number |
| discrepancy | the gap (4 vs 11 -> -7 -> 49) |
| the model's prediction | the guess |
| the target | the hidden right answer |

"The loss function measures the discrepancy between the model's prediction and the target."

**Label note:** say "the guess" when you mean the output of the forward pass, not "the forward pass".

---

## 2. Part B: the shift by one word

**Problem first:** the Dataset must hand the model two lists per sentence: the **input** (words shown) and the **target** (hidden right answers).

**EXAMPLE ONLY:** "the frog jumps" = [0, 5, 6]
- input = [0, 5] (text without its last ID)
- target = [5, 6] (text without its first ID)

| Position (starts at 0) | Model sees so far | Target (hidden next word) |
|---|---|---|
| 0 | [0] | 5 |
| 1 | [0, 5] | 6 |

One sentence gives TWO guesses. Each target is the word one spot to the right of its input.

**His question (NEW sentence):** "the dog runs" = [0, 3, 4]. His answer: input [0, 3], target [3, 4], and he explained how (drop the last for the input, drop the first for the target). RIGHT.

**Label note (free):** "subtracted" is arithmetic; for list items say **removed** or **dropped**.

**Reusable TEST for any pair:**
1. Both lists have the same length.
2. At every position, the target is the ID right after the input's ID there.

**Formal phrasing:** "The target sequence is the input sequence shifted by one token."

---

## 3. Slicing refresher

He had worked with `ids[:-1]`, `ids[1:]` and `torch.tensor`, but asked for a refresher on slicing.

- Syntax: `list[start:stop]`. **start** is INCLUDED, **stop** is NOT.
- A minus number counts from the end (`-1` = last item).
- Empty start = from the beginning; empty stop = to the end.

| Slice | Read it as | On `['a','b','c','d']` |
|---|---|---|
| `[:-1]` | drop the last item | `['a','b','c']` |
| `[1:]` | drop the first item | `['b','c','d']` |

Check on `['p','q','r','s','t']`: `[:-1]` -> p, q, r, s and `[1:]` -> q, r, s, t. RIGHT, both. (Free note: Python prints them with brackets and quotes.)

---

## 4. Part C: the shift in code (`Shift_Dataset_One.py`)

**First run, his code had a bug.** He predicted `len(data)` = 4 (RIGHT) and said "I do not know" for `data[2]` (fine, no penalty). His output printed three whole sentences in each half:

```
4
([[0, 1, 2], [0, 3, 4], [0, 5, 6]], [[0, 3, 4], [0, 5, 6], [0, 7, 8]])
```

**The bug:** he sliced `self.all_ids` (the list of ALL four sentences, so each item is a whole sentence) instead of `IDs` (the ONE sentence fetched with `self.all_ids[i]`). `[:-1]` dropped the last SENTENCE and `[1:]` dropped the first SENTENCE. The line `IDs = self.all_ids[i]` was computed and never used, so every i would have printed the same thing.

**How it was fixed:** one trace-it nudge (what is `self.all_ids` here, and what is each item?). He self-corrected: "OHH, oh my goodness, this makes so much more sense." Output became `([0, 5], [5, 6])`. The two written trace questions were skipped, noted in one line.

**Correction to his closing remark:** he said he could not reason about it because the code was wrong. The wrong output was exactly the clue.

**Reusable TEST for any slice bug:** before reading the slice, ask what list is being sliced and what each item in it is. Items that are lists mean you get lists back.

**Final code (typed and run):**

```python
import torch

all_ids = [
    [0, 1, 2],   # the cat sleeps
    [0, 3, 4],   # the dog runs
    [0, 5, 6],   # the frog jumps
    [0, 7, 8],   # the bird sings
]

class ShiftDataset:
    def __init__(self, all_ids):
        self.all_ids = all_ids

    def __len__(self):
        return len(self.all_ids)

    def __getitem__(self, i):
        IDs = self.all_ids[i]
        input_id = torch.tensor(IDs[:-1])
        target_id = torch.tensor(IDs[1:])
        return input_id, target_id

data = ShiftDataset(all_ids)
print(len(data))
print(data[2])
print(data[0])
```

**Real output:**

```
4
(tensor([0, 5]), tensor([5, 6]))
(tensor([0, 1]), tensor([1, 2]))
```

- `len(data)` runs `__len__`; `data[2]` runs `__getitem__(2)`.
- `return input_id, target_id` returns a pair (round brackets).
- Prediction for `data[0]`: values right ([0, 1] and [1, 2]), but he described the contents instead of writing the printed line exactly (same slip as Day 184). He called the print format cosmetics; conceded in one line. The one non-cosmetic fact: `nn.Embedding` (Step 3) and the DataLoader work on tensors, so `torch.tensor(...)` stays.

**Formal phrasing:** "`__getitem__` returns the (input, target) pair for sample i."

| Formal words | In his code |
|---|---|
| `__getitem__` | the method that runs for `data[2]` |
| sample i | sentence number i (starts at 0) |
| input | `IDs[:-1]` |
| target | `IDs[1:]` |
| pair | two tensors returned together |

**Part C CLOSED.**

---

## 5. Part D: the DataLoader (taught, assigned, NOT run)

Re-exposure with real numbers (Day 146): 6 items, batch size 2.

| shuffle | Batch 1 | Batch 2 | Batch 3 |
|---|---|---|---|
| off | items 0, 1 | items 2, 3 | items 4, 5 |
| on (example) | items 3, 0 | items 5, 1 | items 2, 4 |

Always 3 batches (6 / 2). The DataLoader only asks the class "how many?" (`__len__`) and "item i?" (`__getitem__`), then **stacks** the items of one batch with a new dimension in front.

EXAMPLE ONLY: a batch of 3 inputs [4, 6], [2, 2], [7, 1] stacks to `[[4, 6], [2, 2], [7, 1]]`, shape `torch.Size([3, 2])` (3 rows x 2 columns).

**Assigned file `Shift_Loader_One.py`:** the same `ShiftDataset`, then `DataLoader(data, batch_size=2, shuffle=False)` and a loop printing `input_batch`, `target_batch`, `input_batch.shape`.

**Unanswered (tired stop, honored):**
1. How many times does the loop body run? (use the divide rule)
2. What exactly does `print(input_batch.shape)` show?

Re-post fresh next stream, with his pasted code AND real output.

---

## Slips and patterns this stream

- **Blending neighbors:** loss merged into the forward pass, then into the optimizer. The IN/OUT TEST worked.
- **Step name vs thing it makes:** "the forward pass" instead of "the guess".
- **Predictions described, not written exactly** (repeat of Day 184).
- **Wrong list level when slicing:** the list of sentences instead of one sentence.
- **Label:** "subtracted" for dropped/removed.

## What went well

- Fixed his own bug once pointed at the right line ("OHH").
- Wrote clear how-answers for the shift ("drop the last / drop the first").
- Said "I do not know" and "I am exhausted" honestly; both honored.

## Where we stand

| # | Step | Status |
|---|---|---|
| 1 | Toy text and vocabulary | CLOSED (decode in code + round-trip TEST moved to Step 7) |
| 2 | Dataset class (input and target shifted by one word) | Parts A, B, C CLOSED; Part D (DataLoader) next |
| 3 | Embedding + positional encoding | not started |
| 4 | One block in code | not started |
| 5 | Stack the blocks + output layer | not started |
| 6 | Training loop | not started |
| 7 | Generate text one word at a time; decode + round-trip TEST | not started |

**1 closed, 6 remaining.**

## Files from today

- `Shift_Dataset_One.py` (typed and run; Phase_three/Python_files)
- `Shift_Loader_One.py` (assigned, not yet typed or run)

## Next stream (Day 186)

Motivating opener, trigger, short recap, then Part D (DataLoader) with the two predictions re-posted fresh. After that, Step 2 closes and Step 3 (embedding + positional encoding) begins.
