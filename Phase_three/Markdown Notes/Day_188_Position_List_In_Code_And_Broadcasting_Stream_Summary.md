# Day 188: Position List in Code + Broadcasting (Stream Summary)

**Where we were:** Phase 3 -> Project 3 (generate) -> Step 3 -> Part C (position list in code), then Part D (embedding + position list) started with the prep idea, broadcasting.

**Stream title idea:** Position List in Code + Broadcasting (Day 188/365) | AI Engineering for 365 Days [Horizontal Stream]

---

## 0. The count at the end of the stream

| Step (Project 3, generate) | Status |
|---|---|
| 1 Toy text + vocabulary | CLOSED (Day 184) |
| 2 Dataset class + DataLoader | CLOSED (Day 186) |
| 3 Embedding + position list | A CLOSED, B CLOSED (Day 187), **C CLOSED today**, **D in progress** (broadcasting taught, code not written yet) |
| 4 ONE block in code | Not started |
| 5 Stack the blocks + output layer | Not started |
| 6 Training loop | Not started |
| 7 Generate text + decode + round-trip TEST | Not started |

**7 steps, 2 closed, 5 remaining. 1 part left in Step 3 (D).**

---

## 1. Recap at the start (numbers on screen)

- Vocabulary (size 9): the 0, cat 1, sleeps 2, dog 3, runs 4, frog 5, jumps 6, bird 7, sings 8.
- `nn.Embedding(9, 6)`: TABLE = 9 x 6 (never changes with the IDs you pass); LOOKUP for `[0, 1, 2]` = `[3, 6]`; for `[[0,1],[0,3]]` = `[2, 2, 6]`.
- Position list rule: spot 2w = sin(position x speed), spot 2w+1 = cos(position x speed). Each pair shares one speed.
- Speed table (d_model 8, 4 pairs): 1, 0.1, 0.01, 0.001.
- Day 187 hand result: position 4, spot 3 = cos(4 x 0.1) = cos(0.4) = **0.9211**.

---

## 2. Part C: the position list in code (CLOSED)

### 2.1 What is `w`?
You said you knew it in theory but could not explain it. The sentence that fixed it:

> **`w` is the box number of a pair, counting from 0.**

| spot in the row | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| pair (box) number **w** | 0 | 0 | 1 | 1 | 2 | 2 | 3 | 3 |

It is like the vocabulary: each word has an ID (its number in the word list), each pair of spots has a `w` (its number in the row). The speed formula needs `w` so it knows which pair it is working out the speed for.

### 2.2 The speed list in code
```python
import torch

d_model = 8
pair = 4
w = torch.arange(pair)
speed = 1/10000 ** (w/pair)

print(w)
print(w/pair)
print(10000 ** (w/pair))
print(speed)
```
Your real output (exact, matched the speed table):
```
tensor([0, 1, 2, 3])
tensor([0.0000, 0.2500, 0.5000, 0.7500])
tensor([   1.,   10.,  100., 1000.])
tensor([1.0000, 0.1000, 0.0100, 0.0010])
```

| line | prints | column of the speed table |
|---|---|---|
| `print(w)` | `[0, 1, 2, 3]` | the pair number w |
| `print(w/pair)` | `[0, 0.25, 0.5, 0.75]` | w / 4 |
| `print(10000 ** (w/pair))` | `[1, 10, 100, 1000]` | 10000 ^ (w / 4) |
| `print(speed)` | `[1, 0.1, 0.01, 0.001]` | 1 / that |

Python does `**` before `/`, so `1/10000 ** (w/pair)` means `1 / (10000 ** (w/pair))`. (Cosmetic: `pair` holds the COUNT of pairs, 4.)

Note: you pasted this block instead of typing it (to save time). The later blocks you typed yourself.

### 2.3 The position column and the turn table
You asked what `max_len`, `position` and `torch.outer` are for.

| line | what it makes | why it is there |
|---|---|---|
| `max_len = 5` | the number 5 | how many positions we build rows for (a number we choose) |
| `position = torch.arange(max_len)` | `[0, 1, 2, 3, 4]` | the "position" half of position x speed |
| `turn_table = torch.outer(position, speed)` | a 5 x 4 grid | position x speed for EVERY position and EVERY pair |

`position * speed` would crash (5 positions vs 4 speeds do not match); `outer` multiplies every position by every speed.

| position | x speed 1 | x speed 0.1 | x speed 0.01 | x speed 0.001 |
|---|---|---|---|---|
| 3 | 3 | 0.3 | 0.03 | 0.003 |
| 4 | 4 | **0.4** | 0.04 | 0.004 |

Your real output: the 5 x 4 grid in e-notation (`4.0000e-01` = 0.4, `4.0000e-03` = 0.004) and `torch.Size([5, 4])`. You wrote this block yourself without looking at the reference.

**Your question: "will I learn when to write which chunk of code on my own?" Answer: yes, by working backward from the formula.**

| question to ask yourself | answer | the line that makes it |
|---|---|---|
| What sits inside every sin and cos? | position x speed | (the goal) |
| Where do the speeds come from? | one per pair, from the formula | `speed = 1/10000 ** (w/pair)` |
| Where do the positions come from? | count 0, 1, 2, 3, 4 | `position = torch.arange(max_len)` |
| How do I get every position x every speed? | multiply all combinations | `torch.outer(position, speed)` |

### 2.4 Which spots does each number feed?
The turn table has 4 columns, the row has 8 spots, so **each column feeds TWO spots: sin in the even one, cos in the odd one.**

| turn table column w | number (position 4) | spot 2w gets | spot 2w+1 gets |
|---|---|---|---|
| 0 | 4 | spot 0 = sin(4) | spot 1 = cos(4) |
| 1 | **0.4** | spot 2 = sin(0.4) | spot **3 = cos(0.4)** |
| 2 | 0.04 | spot 4 = sin(0.04) | spot 5 = cos(0.04) |
| 3 | 0.004 | spot 6 = sin(0.004) | spot 7 = cos(0.004) |

- Your answer: "sin fills indexes 0, 2, 4 and cos fills 1, 3, 5." The RULE was right (even = sin, odd = cos). Data fix: a d_model 8 row has spots 0 to 7, so sin fills **0, 2, 4, 6** and cos fills **1, 3, 5, 7**.
- My question said "which spots does it fill" and "it" meant the NUMBER 0.02, not the sin function (my wording caused the slip). The number 0.02 sits in column w = 2, so it feeds **spot 4 = sin(0.02)** and **spot 5 = cos(0.02)**.
- You said torch does the arithmetic and you did not want to compute it by hand: conceded in one line. What torch does NOT decide is WHERE each answer goes; two lines of code decide that.

### 2.5 The fill: `torch.zeros` and step slicing
```python
position_list = torch.zeros(max_len, d_model)
position_list[:, 0::2] = torch.sin(turn_table)
position_list[:, 1::2] = torch.cos(turn_table)
```

| spot | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| `0::2` picks | yes | | yes | | yes | | yes | |
| `1::2` picks | | yes | | yes | | yes | | yes |

- `0::2` = start at spot 0, jump by 2, go to the end. `1::2` = start at spot 1, jump by 2. (`1:2` is different: start at 1, stop BEFORE 2, so only spot 1.)
- `[:, ...]`: the `:` before the comma means all rows.
- `torch.zeros(5, 8)` makes a 5 x 8 grid of placeholders.

| line | rows | spots | what goes in | shape check |
|---|---|---|---|---|
| `[:, 0::2] = torch.sin(turn_table)` | all 5 | 0, 2, 4, 6 | sin of each of the 5 x 4 numbers | 5 x 4 fits 5 x 4 |
| `[:, 1::2] = torch.cos(turn_table)` | all 5 | 1, 3, 5, 7 | cos of the same numbers | 5 x 4 fits 5 x 4 |

**TEST for any slice assignment:** the shape of the slot on the left must equal the shape of what goes in on the right.

You typed the whole file and changed the last print to `position_list[3, 4]` yourself (self-testing). Real output highlights:
- `position_list[3]` = `[0.1411, -0.9900, 0.2955, 0.9553, 0.0300, 0.9996, 0.0030, 1.0000]`, **identical to your Day 187 hand row**.
- `position_list[3, 4]` = `0.0300` = sin(3 x 0.01).
- Row 4, spot 3 printed `9.2106e-01` = **0.9211**, your Day 187 hand answer.
- Row 4 spots 0 and 1 printed `-7.5680e-01` and `-6.5364e-01` (sin(4) and cos(4)).

**One line for chat:** "sin goes into the even spots and cos into the odd spots of every position's row."

**Formal phrasing, mapped word by word:**
> "The positional encoding matrix is precomputed by writing sine values into the even columns and cosine values into the odd columns."

| formal words | what it is in your code |
|---|---|
| positional encoding matrix | `position_list`, 5 x 8 |
| precomputed | built once by a formula, never trained |
| sine values into even columns | `[:, 0::2] = torch.sin(turn_table)` |
| cosine values into odd columns | `[:, 1::2] = torch.cos(turn_table)` |

**Part C CLOSED.**

---

## 3. Part D started: broadcasting (prep piece, taught from scratch)

Part D adds the position list onto the embedding lookup of the [2, 2] batch. The shapes differ, so PyTorch has to line them up: **broadcasting**. You said you did not know it, so it was taught from zero.

### 3.1 First explanation (too stacked, you asked to dumb it down)
Same shape = add spot by spot. Different shape: grid `[[1,2,3],[4,5,6]]` (shape `[2, 3]`) + line `[10, 20, 30]` (shape `[3]`) gives `[[11,22,33],[14,25,36]]`. The line is reused for each grid line; you never write the copying.

### 3.2 Dumbed down: the teacher's bonus list
| | quiz 1 | quiz 2 | quiz 3 |
|---|---|---|---|
| Ana's scores | 5 | 6 | 7 |
| Ben's scores | 8 | 9 | 10 |
| **bonus list (written once)** | +2 | +0 | +1 |
| Ana + bonus | 7 | 6 | 8 |
| Ben + bonus | 10 | 9 | 11 |

**Broadcasting: you write the small list once, and PyTorch reuses it for every line of the big grid.** In Part D the bonus list is the position list and the students are the sentences.

### 3.3 Your question: "what do you mean by a big list and a small list, and how does the addition happen?"
"Big/small list" was loose wording from me. Precisely, compare the SHAPES **from the right end**:

| | shape | right-end number |
|---|---|---|
| grid | `[2, 3]` | 3 |
| line | `[3]` | 3 |

The right ends match (3 numbers across). The grid also has an extra 2 (lines) in front, so PyTorch reuses the line once per grid line, then does the usual spot-by-spot add. `line` itself never changes.

**TEST:** compare the shapes from the right end. If they match there, the extra lines in front get the reused one. If they do not match (for example `[2, 3]` plus `[4]`, since 3 is not 4), PyTorch crashes.

### 3.4 Why it is useful for Part D
Batch `[[0, 1], [0, 3]]` after `nn.Embedding` (d_model 4 for the example) has shape `[2, 2, 4]`. The position rows for positions 0 and 1 have shape `[2, 4]`. Right ends match (2, 4), so the same position rows are reused for each of the 2 sentences.

| | the word's row | + position 0 row | = result |
|---|---|---|---|
| sentence 1, "the" | `[0.2, -0.5, 0.1, 0.9]` | `[0, 1, 0, 1]` | `[0.2, 0.5, 0.1, 1.9]` |
| sentence 2, "the" | `[0.2, -0.5, 0.1, 0.9]` | `[0, 1, 0, 1]` | `[0.2, 0.5, 0.1, 1.9]` |

Position 0 means the same thing in any sentence, so the position rows are written once. A real batch can hold 32 sentences or more.

**One line for chat:** "Broadcasting reuses the smaller tensor across the extra lines of the bigger one, so one position list serves every sentence in the batch."

You said you understood the concept after the bonus-list version. The foggy part (if any) was never named. The comprehension question I posted earlier was withdrawn.

---

## 4. Numbers worth keeping
- Speeds (d_model 8): 1, 0.1, 0.01, 0.001. Turn table: 5 x 4. Position list: 5 x 8.
- Position 3 row: `[0.1411, -0.9900, 0.2955, 0.9553, 0.0300, 0.9996, 0.0030, 1.0000]`.
- Position 4, spot 3: cos(0.4) = 0.9211. Position 3, spot 4: sin(0.03) = 0.0300.
- Broadcasting: `[[1,2,3],[4,5,6]] + [10,20,30] = [[11,22,33],[14,25,36]]`; bonus list `[2,0,1]` on Ana `[5,6,7]` -> `[7,6,8]`, on Ben `[8,9,10]` -> `[10,9,11]`; `[2,3] + [4]` crashes.

## 5. Open items (not chased)
- Own-words answers not given: (a) what `10000 ** (w / pairs)` does to the list `w / pairs`; (b) d_model 6 -> 3 pairs, `w / pairs` for `w = [0, 1, 2]` (0, 0.3333, 0.6667); what `position_list[:, 1::2] = torch.cos(turn_table)` does in your own words; `w` in your own words.
- Broadcasting is at exposure level: one own-words check on NEW numbers is pending.
- Next stream: Part D in code (embedding + position list on the [2, 2] batch -> [2, 2, d_model]).
