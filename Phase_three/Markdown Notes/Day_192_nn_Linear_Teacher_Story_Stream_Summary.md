# Day 192: nn.Linear Re-Teach and the Teacher Marks Story (Stream Summary)

**Series:** AI Engineering for 365 Days | **Day:** 192 / 365
**Category:** Phase 3 → Project 3 (generate) → Step 4 (ONE block in code) → Part A (nn.Linear, then feed-forward in code)

---

## 1. Status at a glance

| Item | State |
|---|---|
| Project 3 | 7 steps, 3 CLOSED (Steps 1 to 3), **4 remaining** (Steps 4, 5, 6, 7) |
| Step 4 | 5 parts (A to E), 0 closed |
| Part A | IN PROGRESS: nn.Linear done at exposure+ level, feed-forward in code is next |
| File typed today | `Linear_Practice_Two.py` (Phase_three/Python_files), output matched the math |
| Stopped at | The ReLU-syntax question (unanswered, re-posted fresh next stream) |

---

## 2. Recap at the open

| Piece | Numbers |
|---|---|
| Step 3 (CLOSED, Day 189) | words `[2, 2, 8]` + position rows `[2, 8]` = `[2, 2, 8]` |
| Part A so far (Day 191) | `nn.Linear(2, 3)`, seed 42, word `[5.0, 2.0]` → `[3.5326, 0.8861, 0.1341]` |

The Day 191 own-words question (how was output spot 3 made?) was re-posted. You answered "rows and columns, I am not sure" and asked for a re-teach with a few things dumbed down. That was the right call.

---

## 3. THE ONE IDEA: one output spot = one grid line + one bias number

`rows and columns` is true for the grid's SHAPE (3 lines x 2 numbers = `[3, 2]`), but it describes what the grid looks like, not what `nn.Linear` does with it.

Your Day 191 run, all numbers on screen:

| Piece | Numbers |
|---|---|
| The word (what goes in) | `[5.0, 2.0]` |
| Grid line 1 (makes output spot 1) | `[0.5406, 0.5869]` |
| Grid line 2 (makes output spot 2) | `[-0.1657, 0.6496]` |
| Grid line 3 (makes output spot 3) | `[-0.1549, 0.1427]` |
| The bias (one add-on number per output spot) | `[-0.3443, 0.4153, 0.6233]` |

Output spot 3 made step by step:

| Step | What happens | The math |
|---|---|---|
| 1 | word's 1st number x grid line 3's 1st number | 5 x -0.1549 = -0.7745 |
| 2 | word's 2nd number x grid line 3's 2nd number | 2 x 0.1427 = 0.2854 |
| 3 | add the two products | -0.7745 + 0.2854 = -0.4891 |
| 4 | add the bias number for spot 3 | -0.4891 + 0.6233 = 0.1342 (code prints 0.1341, more decimals kept) |

Spots 1 and 2 work the same way with grid lines 1 and 2 and bias numbers 1 and 2. The grid has 3 lines because there are 3 output spots, and 2 numbers per line because the word has 2 numbers.

**For chat:** a linear layer makes each output number by multiplying the word by one grid line, adding the products, then adding one bias number.

---

## 4. Real-world version: THE TEACHER MARKS STORY (this one landed: "I understood this so much better")

A teacher turns 2 scores into 3 final marks. Each mark has its own rule for how much each score counts, plus bonus points.

| Piece of the story | Numbers |
|---|---|
| One student's scores (homework, exam) | `[90, 70]` |
| Mark 1 / Mark 2 / Mark 3 rules | (0.7, 0.3) / (0.4, 0.6) / (0.5, 0.5) |
| Bonus for marks 1, 2, 3 | `1, 5, 2` |

| Mark | Homework part | Exam part | Add them | + bonus | Final |
|---|---|---|---|---|---|
| 1 | 90 x 0.7 = 63 | 70 x 0.3 = 21 | 84 | + 1 | 85 |
| 2 | 90 x 0.4 = 36 | 70 x 0.6 = 42 | 78 | + 5 | 83 |
| 3 | 90 x 0.5 = 45 | 70 x 0.5 = 35 | 80 | + 2 | 82 |

`[90, 70]` goes in, `[85, 83, 82]` comes out.

| Teacher story | nn.Linear |
|---|---|
| 2 scores in, 3 marks out | `nn.Linear(2, 3)` (numbers IN first, numbers OUT second) |
| how much each score counts, one line per mark | the grid, `layer.weight`, shape `[3, 2]` |
| bonus points, one per mark | the bias, `layer.bias`, 3 numbers |
| the student's 2 scores | the word going in |

---

## 5. Side question: where do the grid numbers come from?

| Situation | Who picks the grid numbers? |
|---|---|
| Teacher story | the teacher, by hand (0.7, 0.3, 0.4, ...) |
| `nn.Linear(2, 3)` the moment it is created | **random** numbers (0.5406, 0.5869, ...) |
| Why your run repeats | `torch.manual_seed(42)` makes the "random" numbers the same every run |
| After training | **the optimizer step (the nudge step) changes them** |

"Learnable" = the numbers the nudge step is allowed to change. One nudge, from your Day 185 loop: w = 2, input 3, target 10, guess 6, gradient -24, learning rate 0.05, new w = 2 - (0.05 x -24) = **3.2**. A linear layer does this to every grid and bias number at once. **Where it reappears: Step 6 (training loop).**

---

## 6. Check: new student, mark 2

New student: homework 20, exam 90. Mark 2 uses `homework x 0.4`, `exam x 0.6`, bonus 5.

You sent four calculator screenshots:

| Screenshot | What it did |
|---|---|
| `20 x 0.4 = 8` | homework part |
| `90 x 0.6 = 54` | exam part |
| `8 + 54 = 62` | added the products |
| `62 + 5 = 67` | added the bonus |

**67 is correct.** Free note: the reason (why grid line 2 and bonus 2) was thin. Mark 2 is **output spot 2**, so it uses **grid line 2** and **bias number 2**.

---

## 7. Typed and run: `Linear_Practice_Two.py`

```python
import torch

grid = torch.tensor([[0.7, 0.3],
                     [0.4, 0.6],
                     [0.5, 0.5]])
bonus = torch.tensor([1.0, 5.0, 2.0])
scores = torch.tensor([20.0, 90.0])

print(grid.shape)
print(grid.T.shape)

out = scores @ grid.T + bonus
print(out)
```

Your shape predictions: `torch.Size([3, 2])` and `torch.Size([2, 3])`, both **exact**. Real output:

```
torch.Size([3, 2])
torch.Size([2, 3])
tensor([42., 67., 57.])
```

| Mark | Homework part | Exam part | Add them | Bonus | Final | Your output |
|---|---|---|---|---|---|---|
| 1 | 20 x 0.7 = 14 | 90 x 0.3 = 27 | 41 | + 1 | 42 | 42. |
| 2 | 20 x 0.4 = 8 | 90 x 0.6 = 54 | 62 | + 5 | 67 | 67. |
| 3 | 20 x 0.5 = 10 | 90 x 0.5 = 45 | 55 | + 2 | 57 | 57. |

(67 lands in spot 2, the second number. Skipped question, not chased.)

**Your own words on `out = scores @ grid.T + bonus`:**
- `scores @ grid.T` makes `[41, 62, 55]` (right).
- The bonus turns that into `[42, 67, 57]` (right).
- Free note: you described `.T` only. The WHOLE piece `scores @ grid.T` multiplies the scores by each grid line and adds the products, one number per mark.

**Reusable TEST for why `.T` is there** (`@` needs the inner numbers to match):

| | Shapes | Inner numbers | Result |
|---|---|---|---|
| `scores @ grid` | `[2]` and `[3, 2]` | 2 vs 3 | **crash** |
| `scores @ grid.T` | `[2]` and `[2, 3]` | 2 vs 2 | list of **3** |

---

## 8. THE BRIDGE: nn.Linear is this same line

`layer(word)` does `word @ layer.weight.T + layer.bias`.

| Piece | Teacher file (today) | `nn.Linear(2, 3)` (Day 191) |
|---|---|---|
| what goes in | `[20, 90]` | `[5.0, 2.0]` |
| the grid | `grid`, `[3, 2]` | `layer.weight`, `[3, 2]` |
| `@` with the flipped grid | `[41, 62, 55]` | `[3.8768, 0.4707, -0.4891]` |
| the add-on list | `bonus` `[1, 5, 2]` | `layer.bias` `[-0.3443, 0.4153, 0.6233]` |
| what comes out | `[42, 67, 57]` | `[3.5326, 0.8861, 0.1341]` |

**Formal AI-engineer phrasing** (after the plain explanation + example):

> "A linear layer applies a learned affine transformation: output = input times a weight matrix, plus a bias."

| Formal words | What they are in your file |
|---|---|
| input | `scores` (the word) |
| times a weight matrix | `@ grid.T` |
| plus a bias | `+ bonus` |
| learned | the nudge step changes the grid and bonus numbers |

"Weight matrix" here = the Linear grid, **NOT** the attention WEIGHT (the share that adds to 1).

**Where nn.Linear reappears:** W_Q, W_K, W_V, W_O, both feed-forward matrices, the output layer (Step 5), and the nudge in Step 6.

---

## 9. Where the stream stopped

**CATEGORY SWITCH (announced, not yet taught):** Phase 3 → Project 3 → Step 4 → Part A → feed-forward in code.

Earlier work that reappears is your W_1 and W_2 chain on the word `[5, 2]`:

| Stage | Numbers |
|---|---|
| word in | `[5, 2]` |
| after W_1 (3 numbers) | `[5, -3, 12]` |
| after ReLU (negatives become 0) | `[5, 0, 12]` |
| after W_2 (2 numbers) | `[5, 12]` |

**Unanswered question (re-post fresh Day 193):** have you seen ReLU written in PyTorch code, like `torch.relu(...)` or `nn.ReLU()`? The idea is known, the syntax is the question. "No, never" is a fine answer.

---

## 10. Remaining count

| Project 3 step | State |
|---|---|
| 1 Vocabulary | CLOSED (Day 184) |
| 2 Shift + Dataset + DataLoader | CLOSED (Day 186) |
| 3 Embedding + position list | CLOSED (Day 189) |
| 4 ONE block in code | IN PROGRESS: 5 parts, 0 closed |
| 5 Stack the blocks + output layer | not started |
| 6 Training loop | not started |
| 7 Generate text + decode/round-trip | not started |

| Step 4 part | State |
|---|---|
| A nn.Linear, then feed-forward in code | IN PROGRESS (nn.Linear done at exposure+ level) |
| B residual add + layer norm in code | not started |
| C the causal mask (`torch.tril`) | not started |
| D masked attention in code | not started |
| E the Block as an `nn.Module` class | not started |

**7 steps, 3 CLOSED, 4 remaining.**

---

## 11. Pending / parked

- nn.Linear own-words cold check on NEW numbers (offer once, one line)
- Cold checks still pending from earlier days: broadcasting, why the position list is added after the lookup, `w` in his own words, table-vs-lookup shape
- Day 148 corrections to re-check lightly once ("waits = less GPU" wrong; "store as much as they want" half right)
- Parked by his choice: Day 186 DataLoader file confirmation, Day 185 / Day 184 written traces, other leftovers listed in the transfer prompt

**Next: Day 193.** Fresh at stream start = hardest or newest thing first. Keep pushing: 365-day series, Phase 3 is behind schedule.
