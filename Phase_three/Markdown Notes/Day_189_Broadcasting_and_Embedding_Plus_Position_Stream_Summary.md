# Day 189 Stream Summary: Broadcasting + Embedding Plus Position List (Step 3 CLOSED)

**Series:** AI Engineering for 365 Days
**Where we are:** Phase 3 -> Project 3 (GENERATE, writer only) -> Step 3 -> Part D
**End of stream:** Step 3 CLOSED. Step 4 introduced, not started.
**Count:** 7 steps, 3 closed, 4 remaining (4, 5, 6, 7).

> Day-number note: the transfer prompt said "Next is Day 189", so this stream is filed as Day 189 (you said 188). Rename if you disagree.

---

## 1. What we worked on, in order

| # | Topic | Result |
|---|---|---|
| 1 | Recap with real numbers (speed list, turn table, position list, broadcasting) | Done |
| 2 | Broadcasting rebuilt from zero (you said "the entire thing was fuzzy") | Understood fast with a fresh mind |
| 3 | Side question: how to reduce "mind fog" | Answered with a table, then back to the lesson |
| 4 | Broadcasting rule: compare shapes from the right end | Correct on new numbers, with a self-correction |
| 5 | Step 3 Part D: embedding + position list on the [2, 2] batch | Code typed and run, output exact |
| 6 | Own-words check: why add the position list after the lookup | Landed after one trace ("Ohh, I see") |
| 7 | Step 3 closed; Step 4 introduced | Step 4 first question unanswered (you were exhausted) |

---

## 2. Recap at the open (numbers on screen)

| Piece | Real numbers |
|---|---|
| Speed list (d_model 8 = 4 pairs) | 1, 0.1, 0.01, 0.001 |
| Turn table (position x speed) | shape [5, 4]; row 0 = [0, 0, 0, 0]; row 4 = [4, 0.4, 0.04, 0.004] |
| position_list | shape [5, 8]; even spots = sin, odd spots = cos |
| Position 3 row | [0.1411, -0.9900, 0.2955, 0.9553, 0.0300, 0.9996, 0.0030, 1.0000] |

---

## 3. Broadcasting (the idea)

**Problem first.** A teacher has a grid of scores: 2 students (lines) x 3 tests (numbers per line). Every student gets the same bonus list. Without broadcasting you would write the bonus out once per student.

```python
import torch
scores = torch.tensor([[5, 6, 7], [8, 9, 10]])
bonus = torch.tensor([2, 0, 1])
print(scores + bonus)
```

| Student | scores | + bonus (written ONCE) | The math | Result |
|---|---|---|---|---|
| Ana | [5, 6, 7] | [2, 0, 1] | 5+2, 6+0, 7+1 | [7, 6, 8] |
| Ben | [8, 9, 10] | [2, 0, 1] | 8+2, 9+0, 10+1 | [10, 9, 11] |

- The add itself is the normal spot-by-spot add. The only new thing is the **reuse**.
- **One line for chat:** "Broadcasting reuses the smaller tensor across the extra lines of the bigger one."

**Your own-words answer:** "We just need to define the bonus once and PyTorch reuses it without re-asking us for it." Logic correct. Word note: PyTorch saves the **copying**, not the adding. The add is still the normal `+`.

**Reusable TEST:** "If PyTorch did NOT do this, what would I have to write by hand again and again?" If the answer is "the same line repeated", it is broadcasting.

### Formal phrasing, mapped word by word

| Formal word | In our example |
|---|---|
| Broadcasting | the reuse of the bonus list |
| automatically | you never write the copies |
| expands the smaller tensor | bonus (shape [3]) is treated as if repeated for each student |
| to the shape of the larger one | it acts like [2, 3], the same as scores |
| element-wise operations | the spot-by-spot add |
| can run | the `+` works |

> "Broadcasting automatically expands the smaller tensor to the shape of the larger one so element-wise operations can run."

---

## 4. The right-end rule

Compare shapes **from the right end**. If they match there, the extra lines in front reuse the smaller tensor. If not, PyTorch crashes.

| Added together | Shapes | Right ends | Result |
|---|---|---|---|
| scores + bonus | [2, 3] + [3] | 3 and 3 match | WORKS |
| scores + a line of 4 numbers | [2, 3] + [4] | 3 and 4 differ | CRASH |

**Your check on new numbers:** a grid with shape [3, 2], line A with shape [2], line B with shape [3].

| Your answer | Verdict |
|---|---|
| Line A works, line B crashes | RIGHT |
| Line A is reused on 3 lines (you said "initial use + 2 reuses") | RIGHT, same fact counted two ways |
| First guess "both 2 and 3 are in our grid" | Wrong, but you caught it yourself mid-sentence ("actually if I think about it again") |

The gap in the first guess: it matched numbers anywhere in the shape. The 3 counts the LINES, and lines are never matched against anything; they just receive the reuse.

**Reusable TEST:** write both shapes and look ONLY at the last number of each.
- [3, 2] vs [2]: 2 and 2 match, works.
- [3, 2] vs [3]: 2 and 3 differ, crashes.

---

## 5. Side question: mind fog

You asked whether there is a way to suppress mind fog. Answer: you can't switch it off, but you can make it hit later and softer.

| Lever | What to do |
|---|---|
| Sleep | The biggest one. A short night shrinks working memory the next day. |
| Hardest thing first | Put the NEW concept in the first hour. |
| Cap new material | After about an hour, switch to typing code, review, or reps. |
| Breaks | A 5-minute stand, water, stretch between big ideas. Don't scroll. |
| Food | Don't stream on an empty stomach. |
| Stop when exhausted | Pushing through on empty teaches less than sleeping and returning. |

Why today went fast: a fresh brain, and one idea in one table at a time (yesterday's first message stacked several ideas).

---

## 6. Step 3 Part D: embedding + position list on the batch

**Problem.** The embedding table gives the same row to the same ID everywhere. "the" (ID 0) gets the identical row in "the cat" and "the dog". The position list fixes that, and broadcasting lets ONE position block serve BOTH sentences.

**File:** `Position_Embedding_Step3.py` (you typed it, with your own comments).

```python
import torch
import torch.nn as nn

d_model = 8
pair = d_model // 2
max_len = 5

w = torch.arange(pair)
speed = 1 / 10000 ** (w / pair)
position = torch.arange(max_len).float()
turn_table = torch.outer(position, speed)

position_list = torch.zeros(max_len, d_model)
position_list[:, 0::2] = torch.sin(turn_table)
position_list[:, 1::2] = torch.cos(turn_table)

embedding = nn.Embedding(9, d_model)
batch = torch.tensor([[0, 1], [0, 3]])

words = embedding(batch)
pos = position_list[:2]
result = words + pos

print(words.shape)
print(pos.shape)
print(result.shape)
print(words[0, 0])
print(result[0, 0])
```

(In your own file the variables are named `embeddings` and `word`; same logic.)

**Your real output:**

| Line | Output | Why |
|---|---|---|
| `word.shape` | torch.Size([2, 2, 8]) | the IDs' shape [2, 2] + d_model 8 at the end |
| `pos.shape` | torch.Size([2, 8]) | the first 2 rows of the [5, 8] position list |
| `result.shape` | torch.Size([2, 2, 8]) | right ends 8 = 8 and 2 = 2 match; the leading 2 (the sentences) reuses `pos` |

**Spot check** (position 0 row = [0, 1, 0, 1, 0, 1, 0, 1]; even spots add 0, odd spots add 1). The embedding table starts random, so these numbers are yours alone:

| Spot | `word[0,0]` | + position 0 | `result[0,0]` |
|---|---|---|---|
| 0 | 0.1085 | +0 | 0.1085 |
| 1 | -0.3251 | +1 | 0.6749 |
| 2 | 2.0372 | +0 | 2.0372 |
| 3 | -1.4239 | +1 | -0.4239 |
| 4 | 1.5966 | +0 | 1.5966 |
| 5 | 1.3676 | +1 | 2.3676 |
| 6 | -0.5855 | +0 | -0.5855 |
| 7 | -0.1069 | +1 | 0.8931 |

All spots match. You skipped the written shape prediction because you could reason it out ("typing it would take a bunch of time"); noted, not chased.

Small note: the `torch.outer` comment "multiplies them internally" is better as "every position x every speed", which is why it makes a 5 x 4 grid.

---

## 7. Own-words check: why add the position after the lookup?

| Part | Your answer | Verdict |
|---|---|---|
| Why one `pos` block serves both sentences | "Both sentences have columns which have 8 numbers per word's list" | Half right. 8 = 8 is the right end, but the rule checks every number from the right end (8 = 8, 2 = 2, then the extra 2 sentences reuse `pos`). |
| What the table is never told about "the" | First: an unfinished sentence ("it does not about its ID"). After a trace: "the embedding table is never told about the sentence" | Landed after the trace ("Ohh, I see"). Precision: the table IS handed the IDs, but looks each up alone. What it never gets is WHERE each ID sits: the **position**. |

**Reusable TEST:** swap the word order. If the looked-up row doesn't change ("the cat" vs "cat the" both give "the" row 0), the table carries no position information, so we add it.

**Missing fact for Part 2:** `pos` is the position 0 row and the position 1 row. Both sentences have a word at spot 0 and a word at spot 1, so the same two rows fit both. Position rows depend on the spot, not on the sentence.

### Formal phrasing, mapped word by word

| Formal word | In our code |
|---|---|
| Token embeddings | `word`, the rows from the lookup |
| carry no information about order | "the" gets the same row wherever it sits |
| positional encodings | `position_list` |
| are added | `word + pos`, the spot-by-spot add |
| to inject sequence position | each row now depends on where its word sits |

> "Token embeddings carry no information about order, so positional encodings are added to inject sequence position."

---

## 8. Progress table

| # | Step | Status |
|---|---|---|
| 1 | Toy text and vocabulary | CLOSED (Day 184) |
| 2 | Dataset class + DataLoader | CLOSED (Day 186) |
| 3 | Embedding + positional encoding | CLOSED (Day 189) |
| 4 | ONE block in code | NEXT (introduced, not started) |
| 5 | Stack the blocks + output layer | to do |
| 6 | Training loop | to do |
| 7 | Generate text one word at a time | to do |

**Count: 7 steps, 3 closed, 4 remaining.**

---

## 9. Step 4 preview (introduced at the end, not taught)

One writer block, built from pieces you already know cold:

| Piece | Earlier work that reappears |
|---|---|
| masked attention (each word sees only words already written) | self-attention chain, decoder = writer |
| add back + layer norm | residual [7,3] + [2,-4] = [9,-1]; layer norm [1,3,3,5] -> [-1.4142, 0, 0, 1.4142] |
| feed-forward | the small MLP on each word's list, shape in = shape out |

Three new syntax pieces to check before teaching: `nn.Module` (the class every PyTorch model lives in, with a `forward` method), `nn.Linear` (a layer that multiplies a list by a learnable weight matrix), `torch.tril` (builds the "only look backward" grid).

**Open question for next stream:** which of these three have you seen before, and which should be taught from scratch?

---

## 10. Carried to the next stream (not chased)

- Step 4 zero-assumption question (above).
- Own-words check on broadcasting on brand-new numbers (once).
- Own-words check: why the position list is added after the lookup, and why one position block serves every sentence (once, on new numbers).
- Earlier parked items: `w` in your own words, the cos line in your own words, a cold TABLE vs LOOKUP check, own-words on `10000 ** (w / pairs)`.

**Resources note:** everything this stream was hand-invented toy numbers, calculator arithmetic, and self-generated tensors. Nothing copyrighted was used.
