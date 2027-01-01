# Day 182 — Layer Norm in Code + Dunder Methods Taught (Stream Summary)

**Series:** AI Engineering for 365 Days
**Category:** Phase 3 → Transformer Architecture → Block pieces → Layer norm in code, then Phase 3 → PyTorch Fundamentals → Datasets, dataloaders, and data pipelines (dunder methods)

---

## 1. Session at a glance

| Item | Status |
|---|---|
| Trigger phrase | Exact, first try |
| Stream-safety flag | Raised at the open (run `cls`, crop pasted output: the terminal path shows the Windows account name) |
| Recap with numbers | Done (feed-forward, MoE, residual, layer norm by hand) |
| Layer norm in code | **CLOSED** (code and output match the hand run) |
| Own-words check on the divide by the count | Closed by his call (arithmetic known); one gap noted (see section 4) |
| Dunder methods (`__len__`, `__getitem__`) | Taught from scratch, **not yet typed**. Moved to the start of Day 183 |
| Dataset gap-fill | **MERGED** into the first ~12 minutes of Project 3 |
| Steps left before Project 3 | **0** |
| Optional block-assembly table | Parked (Project 3 builds the block in code) |

---

## 2. Recap, numbers on screen

| Piece | The numbers |
|---|---|
| Feed-forward | [5,2] → [5,12] and [1,4] → [7,9]. The same W_1 and W_2 tables run on every word, whether there are 1 or 500 |
| MoE | 6 experts × 20 = 120 stored, only 20 used by one word |
| Residual | [7,3] + [2,-4] = [9,-1]. If the layer outputs [0,0], the word survives as [7,3] |
| Layer norm (by hand) | [1,3,3,5]: mean 3, centered [-2,0,0,2], squares add to 8, 8 / 4 = 2, spread √2 = 1.4142, final [-1.4142, 0, 0, 1.4142] |

---

## 3. Layer norm in code

```python
import torch

x = torch.tensor([1., 3., 3., 5.])

mean = x.mean()
centered = x - mean
spread = (centered ** 2).mean().sqrt()
final = centered / spread

print("x:", x)
print("mean:", mean)
print("centered:", centered)
print("spread:", spread)
print("final:", final)
print("centered adds to:", centered.sum())
```

**Real output (his):**

```
x: tensor([1., 3., 3., 5.])
mean: tensor(3.)
centered: tensor([-2.,  0.,  0.,  2.])
spread: tensor(1.4142)
final: tensor([-1.4142,  0.0000,  0.0000,  1.4142])
centered adds to: tensor(0.)
```

| Step | Hand run | His output | Code line |
|---|---|---|---|
| mean (the average) | 3 | `tensor(3.)` | `x.mean()` |
| centered list | [-2, 0, 0, 2] | `tensor([-2., 0., 0., 2.])` | `x - mean` |
| spread (how far the numbers sit from the average) | √(8/4) = 1.4142 | `tensor(1.4142)` | `(centered ** 2).mean().sqrt()` |
| final list | [-1.4142, 0, 0, 1.4142] | `tensor([-1.4142, 0.0000, 0.0000, 1.4142])` | `centered / spread` |

- **TEST that passed:** after centering, the list adds to 0 (`tensor(0.)`).
- `0.0000` is just PyTorch printing every number in the list with the same number of decimals.
- `.mean()` and `.sqrt()`: he had used them before, no re-teach.
- **Extra fact (no quiz):** real `nn.LayerNorm` does what these 6 lines do, plus a tiny epsilon (a safety number so it never divides by zero) and a learned scale and shift (two small tables the model trains, starting at 1 and 0).
- Code note: the spread uses the divide-by-count version (mean of the squares, then square root), not `torch.std`'s default (which divides by n − 1), so it matches the hand numbers.

**Formal phrasing (from Day 181, now backed by running code):**
"Layer normalization subtracts the mean and divides by the standard deviation of each token's vector, so every token has zero mean and unit variance."

| Formal words | What it is in your code |
|---|---|
| each token's vector | one word's list (`x`) |
| subtracts the mean | `centered = x - mean` |
| zero mean | `centered.sum()` printed 0 |
| divides by the standard deviation | `final = centered / spread` |
| unit variance | after dividing, the spread of `final` is 1 |

---

## 4. Own-words check: why divide by the count?

| What he said | Verdict |
|---|---|
| Order is square, then average, then square root | **RIGHT**. "The mean finds the average" IS the divide by the count |
| "`** 2` gives me 16" | **WRONG**. `** 2` squares EACH number separately and returns a list: [4, 0, 0, 4]. No 16 appears. `.mean()` then adds them (8) and divides by 4 → **2**, and `.sqrt()` gives **1.4142** |
| "We need one number" (as the reason) | **Thin**. Adding the squares also gives one number (8) |
| "The square root removes the negatives" | **Mix-up**. The SQUARING removes the negatives; the square root UNDOES the squaring (brings the size back to the scale of the original numbers) |
| List A [-1, 1]: 2 / 2 = 1, root 1 | **RIGHT** (word note: say "square root", not "square") |
| List B [-1, 1, -1, 1] | Not answered. Answer: 4 / 4 = 1, root **1** |

Where the negatives go in the chain:

| Step | List or number | Negatives left? |
|---|---|---|
| centered | [-2, 0, 0, 2] | YES, the -2 |
| `** 2` | [4, 0, 0, 4] | NO |
| `.mean()` | 2 | NO |
| `.sqrt()` | 1.4142 | NO (none to remove) |

**Why the divide by the count matters** (both lists already centered):

| List | Squares | Total | Count | Root of the total only | Root of total / count |
|---|---|---|---|---|---|
| A: [-1, 1] | [1, 1] | 2 | 2 | 1.4142 | **1** |
| B: [-1, 1, -1, 1] | [1, 1, 1, 1] | 4 | 4 | 2 | **1** |

Same pattern, double the length, same spread. Without the divide by the count, B would give 2.

**Reusable TEST:** same pattern, longer list: should the spread change? If it does, the divide by the count is missing.

He said the arithmetic was basic and asked to move on. Conceded, step closed.

---

## 5. NEW today: dunder methods (taught from scratch)

He had heard `__len__` and `__getitem__` mentioned in an earlier chat but never learned them.

**The problem:** Python doesn't know what "how many" or "item 0" means for a class you wrote.

```python
class Gradebook:
    def __init__(self):
        self.scores = [72, 88, 95]

book = Gradebook()
print(len(book))     # TypeError: object of type 'Gradebook' has no len()
print(book[0])       # TypeError: 'Gradebook' object is not subscriptable
```

**The fix:** two methods with fixed names ("dunder" = double underscore):

```python
class Gradebook:
    def __init__(self):
        self.scores = [72, 88, 95]

    def __len__(self):
        return len(self.scores)

    def __getitem__(self, i):
        return self.scores[i]

book = Gradebook()
print(len(book))     # 3
print(book[0])       # 72
print(book[2])       # 95
```

| What you type | What Python secretly calls | What comes back |
|---|---|---|
| `len(book)` | `book.__len__()` (the how-many method) | 3 |
| `book[0]` | `book.__getitem__(0)` (the give-me-item-number-i method) | 72 |
| `book[2]` | `book.__getitem__(2)` | 95 |

- `i` is the index (the position number). It starts at 0.
- **Why it matters:** a data loader only asks the dataset two things: how many items (`__len__`) and item number i (`__getitem__`). A Dataset class is exactly these two methods.

**DataLoader re-exposure (EXAMPLE ONLY):** dataset of 6 items (0 to 5), batch size 2.

| Shuffle | Batches handed out | Number of batches |
|---|---|---|
| off | [0, 1], [2, 3], [4, 5] | 3 |
| on | e.g. [3, 0], [5, 1], [2, 4] | 3 |

Shuffle changes the order; each item still appears exactly once.

**Formal phrasing: to come after he types it on Day 183.**

---

## 6. File note

- He ran the layer norm code with the command `py DataLoader_practice_one.py`. That means the layer norm code is probably sitting INSIDE `DataLoader_practice_one.py`, overwriting the Day 146 dataloader code. Check with `dir`, and VS Code's Timeline panel can restore the old version if wanted.
- `LayerNorm_Practice_One.py` (the name given) may not exist. `Dunder_Practice_One.py` was NOT created.

---

## 7. Next stream (Day 183) — start of Project 3

1. **First, while fresh (~12 minutes on his own clock): dunder methods.** Create `Dunder_Practice_One.py` in `Phase_three/Python_files`, type the `Gradebook` class, with the list `[60, 81, 99, 74]` and the prints `print(len(book))`, `print(book[1])`, `print(book[3])`. **Write the prediction of the three printed numbers BEFORE running.** Send code, prediction and real output.
2. Then the formal phrasing table for `__len__` and `__getitem__`.
3. Then **Project 3** (roadmap: a basic transformer from scratch that translates simple sentences OR generates short text). Data is hand-invented toy data only (copyright-free rule).
4. Before the stream: run `cls`, crop pasted terminal output (it shows the Windows account name).

---

## 8. One-line takeaways

- Layer norm = 6 lines: mean → subtract → square, average, square root → divide.
- `** 2` works on EACH number; it does not return one number.
- Squaring removes the negatives; the square root undoes the squaring.
- Same pattern, longer list: the spread must NOT change (that is the divide by the count).
- `__len__` = how many items; `__getitem__(i)` = give me item number i. A Dataset is those two methods.
