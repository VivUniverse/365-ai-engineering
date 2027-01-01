# Day 186 Stream Summary: DataLoader, nn.Embedding and the Position List

**Series:** AI Engineering for 365 Days
**Where we are:** Phase 3 → Project 3 (generate short text, a writer-only transformer built from scratch in PyTorch)
**Data rule:** only hand-invented toy text and numbers (copyright-free). Nothing from the 2017 paper on screen.

---

## Where we ended

| Item | Status |
|---|---|
| Project 3 | 7 steps total |
| Step 1: toy text and vocabulary | CLOSED (Day 184) |
| Step 2: dataset class + DataLoader | **CLOSED today** |
| Step 3: embedding + positional encoding | IN PROGRESS |
| Steps 4 to 7 | open |
| **Steps remaining** | **5** (Steps 3 to 7) |

**Step 3 is split into 4 parts** (the split is only for tracking, nothing was added):

| Part | What it is | Status |
|---|---|---|
| A | `nn.Embedding` refresher | **CLOSED** |
| B | Position list: why it exists, the add, sin/cos of position x speed | IN PROGRESS |
| C | Position list in code (`torch.sin`, `torch.cos`, the speeds) | not started |
| D | Embedding + position list added on the `[2, 2]` batch from the loader | not started |

---

## Opening recap

**Vocabulary** (numbered word list, size 9): the 0, cat 1, sleeps 2, dog 3, runs 4, frog 5, jumps 6, bird 7, sings 8.

**The shift:** "the frog jumps" = [0, 5, 6] → input [0, 5], target [5, 6].

| Loop step | IN | OUT |
|---|---|---|
| forward pass (the guess step) | input | a guess |
| loss (the error step) | guess + target | ONE number |
| backward pass (the gradient step) | the loss | which way, how hard |
| optimizer step (the nudge step) | gradients | new weights |

---

## Step 2, Part D: the DataLoader (CLOSED)

**Idea:** the DataLoader only asks your class two things, "how many?" (`__len__`) and "item i?" (`__getitem__`). Then it **stacks** the items of each batch with a new dimension in front.

**Code (`Shift_Loader_One.py` version):**

```python
import torch
from torch.utils.data import DataLoader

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
loader = DataLoader(data, batch_size=2, shuffle=False)

for input_batch, target_batch in loader:
    print(input_batch)
    print(target_batch)
    print(input_batch.size())
```

**Real output (his run):**

| Pass | `input_batch` | `target_batch` | shape |
|---|---|---|---|
| 1 | [[0, 1], [0, 3]] | [[1, 2], [3, 4]] | torch.Size([2, 2]) |
| 2 | [[0, 5], [0, 7]] | [[5, 6], [7, 8]] | torch.Size([2, 2]) |

Extra prints that also matched: `len(data)` = 4, `data[2]` = `(tensor([0, 5]), tensor([5, 6]))`, `data[0]` = `(tensor([0, 1]), tensor([1, 2]))`.

**Predictions:**
- Shape `torch.Size([2, 2])`: RIGHT, and written exactly as Python prints it (first time he wrote the exact printed line instead of describing it).
- How many times the loop body runs: first said 4 (counted sentences). Correct is **2**. The loop runs once per **batch**, not once per sentence.

**Reusable TESTs:**
- Number of passes = items / batch size (4 / 2 = 2; earlier example 6 / 2 = 3).
- Shape of a batch = [items per batch, length of one item] = [2, 2].
- `.size()` is a method (brackets), `.shape` is an attribute (no brackets). Same answer.

**Formal phrasing, mapped word by word:** "A DataLoader batches samples and stacks them into tensors."

| Word | In our code |
|---|---|
| DataLoader | `loader`, asks the class "how many?" and "item i?" |
| batches | groups of 2 items, 4 / 2 = 2 groups |
| samples | the (input, target) pairs from `__getitem__` |
| stacks | glues items with a new dimension in front |
| into tensors | `input_batch` and `target_batch`, each [2, 2] |

---

## Step 3, Part A: `nn.Embedding` refresher (CLOSED)

He remembered the syntax but asked for a refresher "for more exposure": a short re-exposure with real numbers was given.

**Two different things:**

| Thing | Shape | Where it comes from |
|---|---|---|
| the TABLE | vocabulary size x d_model | the two numbers typed in `nn.Embedding(9, 6)` |
| the LOOKUP | shape of the IDs you pass in, with d_model added at the end | only the rows you asked for |

**Code (`Embedding_Practice_One.py`):**

```python
import torch
import torch.nn as nn

embeddings = nn.Embedding(9, 6)

one_sentence = torch.tensor([0, 1, 2])
print(embeddings(one_sentence))
print(embeddings(one_sentence).shape)

batch = torch.tensor([[0, 1], [0, 3]])
print(embeddings(batch).shape)
```

**Real output:** `torch.Size([3, 6])` and `torch.Size([2, 2, 6])` (the numbers in the first print are random).

**His question:** "why 9, 6 in the code but [3, 6] out?" Answer: 9 x 6 is the TABLE (one row per word, 6 numbers per word). The lookup returns only the rows for the 3 IDs passed. The 9 only says which IDs are legal (0 to 8).

**His own test:** changed the input to `[0, 1, 2, 4]` and correctly predicted [4, 6]. The table stays 9 x 6.

**New-numbers check:** `nn.Embedding(12, 8)` with a grid of 3 lines x 5 IDs:
- Lookup: `torch.Size([3, 5, 8])`, RIGHT (after counting the IDs inside ONE line).
- Table: 12 x 8 (told plainly, his written answer mixed table and lookup).

**Label fix, list vs ID:**

| Word | What it is |
|---|---|
| list | one sentence, like `[0, 1, 2, 4]` |
| ID | ONE number inside a list |

One list can hold many IDs. The shape counts the IDs, not the lists.

**Reusable TESTs:**
- The TABLE is the two numbers in the brackets of `nn.Embedding(, )`.
- The LOOKUP is the shape of the IDs you pass in, plus d_model at the end.
- To read a grid's shape, count the lines first, then the IDs inside one line.

**Formal phrasing:** "An embedding layer maps each token ID to a learnable dense vector." (embedding layer = the table; token ID = a word's row number; maps = looks up that row; learnable = the nudge step changes the numbers; dense vector = the list of numbers for one word.)

---

## Step 3, Part B: the position list (IN PROGRESS)

**The problem:** the embedding table gives a word the same list wherever it sits. "the" at position 0 and "the" at position 2 would look identical.

**The fix:** add a fixed position row, spot by spot. It is made by a formula, never trained, and the shape does not change.

**d_model = 4 position rows** (2 pairs, speeds 1 and 0.01; calculator in RAD):

| Position | spot 0: sin(p x 1) | spot 1: cos(p x 1) | spot 2: sin(p x 0.01) | spot 3: cos(p x 0.01) |
|---|---|---|---|---|
| 0 | 0 | 1 | 0 | 1 |
| 1 | 0.8415 | 0.5403 | 0.0100 | 1.0000 |
| 2 | 0.9093 | -0.4161 | 0.0200 | 0.9998 |

**Same word, two positions** (example list for "the" = [0.2, -0.5, 0.1, 0.9]):

| | spot 0 | spot 1 | spot 2 | spot 3 |
|---|---|---|---|---|
| final list at position 0 | 0.2 | 0.5 | 0.1 | 1.9 |
| final list at position 2 | 1.1093 | -0.9161 | 0.1200 | 1.8998 |

**What he said (and it was right):** he knows what positional encoding does; the formula and the way the syntax is worded are the foggy part. His spot rule, even spots (0, 2, 4, 6) use **sin**, odd spots (1, 3, 5, 7) use **cos**, is RIGHT for d_model = 8.

**Fixes and additions:**
- sin and cos do not add positions. They **MAKE** the numbers of the position row, and the **+** puts that row onto the word's list.
- sin and cos of WHAT? **position x speed.** Spots come in pairs (even spot + odd spot), and each pair shares one speed.

**d_model = 8, speeds 1, 0.1, 0.01, 0.001, position 3:**

| Pair of spots | Speed | Inside brackets (3 x speed) | sin (even spot) | cos (odd spot) |
|---|---|---|---|---|
| 0 and 1 | 1 | 3 | 0.1411 | -0.9900 |
| 2 and 3 | 0.1 | 0.3 | 0.2955 | 0.9553 |
| 4 and 5 | 0.01 | 0.03 | 0.0300 | 0.9996 |
| 6 and 7 | 0.001 | 0.003 | 0.0030 | 1.0000 |

Position-3 row: [0.1411, -0.9900, 0.2955, 0.9553, 0.0300, 0.9996, 0.0030, 1.0000].

**One-line version for chat:** "Spot 2w is sin(position x speed), spot 2w+1 is cos(position x speed), and each pair of spots shares one speed."

**Reusable TEST:** sin/cos make the row, + puts it on the word.

**Still open:** the check question (d_model 8, position 4, which function is at spot 3, what goes inside the brackets, what is the value) was not answered yet.

---

## Mistakes that became lessons today

| What happened | Fix |
|---|---|
| Loop passes counted as 4 (sentences) | passes = items / batch size |
| `9, 6` expected as the output shape | TABLE vs LOOKUP, two different shapes |
| "one ID because it is one list" | list = one sentence, ID = one number inside it |
| "added by the code" for cos | typo, no penalty |

**Wins:** wrote the exact `torch.Size([2, 2])` line, tested his own rule by changing the code (`[0, 1, 2, 4]` → [4, 6]), and stated his sin/cos spot rule himself.

---

## Next stream (Day 187)

1. Recap with numbers on screen, then the step count.
2. Step 3 Part B: re-pose the position-4, spot-3 question (d_model 8), then close it with the formal phrasing.
3. Step 3 Part C: the position list in code. Claude writes it, he types it, then explains what happens internally.
4. Step 3 Part D: embedding + position list on the `[2, 2]` batch, checking the shape.
