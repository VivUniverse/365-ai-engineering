# Day 172: Positional Encoding, the TURN Table in Code, and "One TURN In, Two Numbers Out"

**Series:** AI Engineering for 365 Days
**Where we are:** Phase 3 → Transformer Architecture → Positional Encoding → Step 7 (the code) → piece 4
**Stopped:** tired, mid piece 4. Honored right away.

---

## 1. What got CLOSED today

| Topic | Status |
|---|---|
| ROW and COLUMN (counting them on a table) | CLOSED |
| Shape = [number of ROWs, number of COLUMNs] | CLOSED |
| Step 7 **piece 3**: the TURN table built with `torch.outer` | CLOSED |
| The "4 numbers instead of 2" mystery from Day 171 | SOLVED |
| TURN = position × speed (distance the dot has travelled along the rim) | CLOSED |
| One TURN in → two numbers out (sin = HEIGHT, cos = SIDEWAYS) | CLOSED |

## 2. Still OPEN

| Topic | Where it stands |
|---|---|
| How many numbers one position's list holds (wheels vs positions) | slip repeated twice, re-taught once, **question unanswered** |
| The spot rule (which spot holds sin, which holds cos) | shown as a table, not closed |

---

## 3. ROWs and COLUMNs (from scratch)

You said the first explanation was too technical and didn't check whether it landed. Fair. We rebuilt it on a gradebook.

| | Math | Art | Music |
|---|---|---|---|
| Dara | 70 | 85 | 90 |
| Eli | 60 | 75 | 80 |
| Faye | 95 | 65 | 100 |
| Gus | 85 | 90 | 70 |

- **ROW** = one horizontal line. Here, one student each. **4 ROWs.**
- **COLUMN** = one slot inside a line, the same slot in every line. Here, one subject each. **3 COLUMNs.**
- **Shape** = ROWs first, then COLUMNs: `torch.Size([4, 3])`.

You counted students for ROWs and subjects for COLUMNs, and you said how you counted. Correct.

**Mapping onto the TURN table:**

| Gradebook | TURN table |
|---|---|
| student (one ROW) | position (one ROW) |
| subject (one COLUMN) | wheel (one COLUMN) |

Your answer for a table with 3 positions and 5 wheels: `torch.Size([3, 5])`, first number counts positions, second counts wheels. Correct. (Free note: it is `torch.Size` with a capital S. Python is case-sensitive.)

---

## 4. Piece 3: the TURN table in one line of code

**The problem first.** Every position must meet every speed once.

| Table | Multiplications |
|---|---|
| 4 positions × 2 wheels | 4 × 2 = 8 |
| 3 positions × 5 wheels | 3 × 5 = 15 |
| 1,000 positions × 256 wheels (a real model, example) | 256,000 |

Nobody types 256,000 multiplications, so we want one line.

**Your guess was `torch.stack`.** Good thinking, wrong tool: stack only places lists next to each other (your paper strips). It never multiplies.

**The tool: `torch.outer(first_list, second_list)`.** Every number in the first list gets multiplied by every number in the second list. Result: one ROW per number in the first list, one COLUMN per number in the second.

### Your final working file

```python
import torch

num_wheels = 2
wheels = torch.arange(2)
ratio = wheels/num_wheels
speed = 1 / 10000 ** ratio

positions = torch.arange(4).float()
turn_table = torch.outer(positions, speed)

print(wheels)
print(ratio)
print(speed)
print(positions)
print(turn_table)
print(turn_table.shape)
```

### Your real output

```
tensor([0, 1])
tensor([0.0000, 0.5000])
tensor([1.0000, 0.0100])
tensor([0., 1., 2., 3.])
tensor([[0.0000, 0.0000],
        [1.0000, 0.0100],
        [2.0000, 0.0200],
        [3.0000, 0.0300]])
torch.Size([4, 2])
```

This matches the hand table exactly (position 3 → 3.0000 and 0.0300).

### The mystery: why 4 numbers instead of 2?

Your first run had `wheels = torch.arange(4)`, so `wheels` held **4** numbers (0, 1, 2, 3), and everything after it had 4 numbers too. The shape came out `torch.Size([4, 4])` instead of `[4, 2]`.

| Your line | Its job |
|---|---|
| `num_wheels = 2` | only the **divisor** in `ratio = wheels / num_wheels` |
| `wheels = torch.arange(2)` | makes the list itself, so the number **inside** `arange( )` decides how many wheels you get |

The code I pasted used the *word* `num_wheels` inside the brackets, so one number controls both. Your file uses the digit 2 in both places. It works, but if you change `num_wheels` later, `arange(2)` will not follow. Loose end, no rush.

### Other small things

- **`.float()`** turns 0, 1, 2, 3 into 0., 1., 2., 3. so they match the decimal speeds.
- **`1.0000e-02`** is just 0.01 written another way (`e-02` = move the decimal point 2 places left).
- **Why 2 wheels?** Only because it makes a small table you can check by hand. In a real model, the number of wheels is chosen so the position list is as long as the embedding (`d_model`), so the two can be added.

---

## 5. Piece 4: from TURN to a (HEIGHT, SIDEWAYS) pair

### TURN (rebuilt when it felt foggy)

**TURN = how far the dot on the wheel's rim has travelled.** Each wheel moves a fixed distance per position (its **speed**). A full lap is 6.28.

| Wheel | Speed | Position | TURN = position × speed |
|---|---|---|---|
| wheel 0 | 1 | 3 | 3 × 1 = **3** |
| wheel 1 | 0.01 | 3 | 3 × 0.01 = **0.03** |

Your check: speed 0.1 at position 5 → 0.1 × 5 = **0.5**. Right. (It means the dot has travelled 0.5 along the rim, under a quarter lap of 1.57.)

### One TURN in, two numbers out (calculator in RAD)

| TURN (in) | HEIGHT = sin(TURN) | SIDEWAYS = cos(TURN) |
|---|---|---|
| 3 | 0.1411 | -0.9900 |
| 0.03 | 0.0300 | 0.9996 |
| 0.5 | 0.4794 | 0.8776 |
| 2 | 0.9093 | -0.4161 |

You answered that two numbers come out and named them HEIGHT and SIDEWAYS. You guessed this yourself on Day 171, so drop the "assuming".

### The position list = each wheel's pair, one after another

| Spot in the list | Holds | Comes from |
|---|---|---|
| spot 0 | 0.1411 | wheel 0, HEIGHT |
| spot 1 | -0.9900 | wheel 0, SIDEWAYS |
| spot 2 | 0.0300 | wheel 1, HEIGHT |
| spot 3 | 0.9996 | wheel 1, SIDEWAYS |

Finished position-3 list: **[0.1411, -0.9900, 0.0300, 0.9996]**. The pairs are never added to each other.

### Where it got shaky: wheels vs positions

You answered 6 for "3 wheels, each wheel gives a pair", which is the right number. But your sentence said "3 wheels means 3 positions" and "one position gives 2 numbers". Those are mixed up.

| Who | How many numbers |
|---|---|
| one **wheel** (its HEIGHT, SIDEWAYS pair) | **2** |
| 3 wheels | 2 × 3 = **6** |
| one **position's** list (all the wheels' pairs one after another) | wheels × 2 |

- The **2 belongs to one wheel**, because a wheel makes one pair.
- The list length depends only on the **number of wheels**. The number of positions does not change it.
- Wheels and positions are **not tied together**. You can have any number of each.

**Worked example only (4 wheels):** 4 wheels × 2 numbers per wheel = **8 numbers** in one position's list.

---

## 6. Where we stopped (tired, honored immediately)

One question is waiting, and we will rebuild it from scratch at the start of the next stream before you answer it:

> A model uses **7 wheels**, and each wheel gives one pair (HEIGHT, SIDEWAYS). How many numbers does the list for ONE position hold?

"I don't know what it means" is not a basics problem. It tells us the word-swap needs a cleaner build.

---

## 7. What is left before encoder-decoder

| # | Step | What it does |
|---|---|---|
| 1 | Piece 4 (in progress) | finish the pair idea, the spot rule, and put sin and cos into the position list in code |
| 2 | Piece 5 | add the position list to the embeddings and check shapes |
| 3 | Part C | the formal names (frequency, wavelength, d_model, 10,000), mapped onto your code |

After that: encoder-decoder / cross-attention, modern improvements (Flash Attention, KV caching, MoE), Dataset gap-fill, then Project 3.

---

## 8. Formal AI-engineer phrasing (read when rested; mapped to what you built)

| Formal phrase | Plain meaning on your numbers |
|---|---|
| "the outer product of positions and speeds" | every position × every speed, e.g. 3 × 0.01 = 0.03 |
| "a tensor of shape [4, 2]" | 4 ROWs (positions) × 2 COLUMNs (wheels) |
| "the argument to sin and cos is the phase" | the TURN: position × speed |

---

## 9. Before you go live next time

Your terminal prompt and every traceback show your Windows account name in the file path, and it appeared in pasted output again today. Type `cls` before going live, and crop pasted output if you would like to keep it private. Your call.
