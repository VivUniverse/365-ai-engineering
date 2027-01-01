# Day 202: Output Layer, the Linear Count, and the TinyWriter Model (Stream Summary)

**Series:** AI Engineering for 365 Days | **Date:** 2026-12-02 | **Day:** 202 (your count; the whole chat counts as Day 202)
**Where:** Phase 3 → Project 3 (generate) → Step 5 (stack the Blocks + output layer)
**Stream length:** about 76 minutes (you stopped exhausted)

---

## 1. Where we stand

Project 3 has 7 steps. **4 are closed, 3 remain.** Step 5 is still IN PROGRESS.

| # | Step | Status |
|---|---|---|
| 5 | Stack the Blocks + output layer | stacking CLOSED (Day 200); output layer taught; `TinyWriter_Step5.py` typed and run, ONE line left to fix |
| 6 | Training loop: forward, loss, backward, optimizer step | not started |
| 7 | Generate text one word at a time and check it | not started |

---

## 2. What we worked on today

1. **The output layer** is the last `nn.Linear` in the model. It gives every word in the vocabulary (the numbered word list) a score.
2. **The Linear count rule**, rebuilt twice on new numbers.
3. **Where the bias values come from** (they start random, then the nudge step changes them).
4. **The whole model in one class (`TinyWriter`)**, read line by line and followed with ONE word.
5. **An order-the-steps exercise** (you proposed it, we tried it, you judged it was not working, and we switched back).
6. **You typed the full `TinyWriter_Step5.py`, ran it, and read your first error.**

---

## 3. The Linear rule (the main thing to keep)

`nn.Linear(a, b)` has two numbers in the brackets:
- **a** = numbers coming IN on ONE word's line
- **b** = numbers going OUT on ONE word's line (the **output spots**)

| Part | Count |
|---|---|
| Grid (`layer.weight`) | b lines × a numbers |
| Bias (`layer.bias`) | b (one add-on number per output spot) |
| Total | (b × a) + b |

**Two tests:**
- **Output shape:** the data's lines stay, and the tool's second number becomes the new last number. [6, 5] through `nn.Linear(5, 8)` gives [6, 8].
- **Touching numbers:** the tool's FIRST number must equal the data's LAST number (5 and 5), the same touching rule as `@`.

**The counts come from the TOOL's brackets, never from the data.** The data's number of words never enters the count, because the tool is built once and reused on every word. The bias never changes the shape: it is added spot by spot, like the bonus list [2, 0, 1] on Ana and Ben.

**Your checks today:**

| Data | Tool | Output | Grid | Bias | Total | Result |
|---|---|---|---|---|---|---|
| [5, 4] | `nn.Linear(4, 6)` | [5, 6] | 24 | 6 | 30 | grid right; shape right after a hint; bias guessed while rushed |
| [6, 5] | `nn.Linear(5, 8)` | [6, 8] | 40 | 8 | 48 | first try used the DATA numbers (6 × 5); second try ALL FOUR RIGHT |

Closed for today. Next stream starts with one cold check on new numbers.

### Worked example (made-up numbers): `nn.Linear(3, 4)` on ONE word [2, 1, 3]

| Output spot | Grid line | Multiply, then add | + bias | Score |
|---|---|---|---|---|
| 0 | [1, 0, 2] | 2×1 + 1×0 + 3×2 = 8 | +1 | 9 |
| 1 | [0, 1, 1] | 2×0 + 1×1 + 3×1 = 4 | −2 | 2 |
| 2 | [2, 1, 0] | 2×2 + 1×1 + 3×0 = 5 | +0 | 5 |
| 3 | [1, 1, 1] | 2×1 + 1×1 + 3×1 = 6 | −1 | 5 |

Output [9, 2, 5, 5]. Grid 4 × 3 = 12, bias 4, total 16.

---

## 4. Where do the bias values come from?

Your question: "how do we compute our bias numbers?" **They are not computed from your data.** They start as small random numbers (seed 42 gave bias [−0.3443, 0.4153, 0.6233] for `nn.Linear(2, 3)`), and the nudge step changes them, using the same rule as the weights.

Your Day 185 loop with one bias added (input 3, target 10, learning rate 0.05):

| | Weight `w` | Bias `b` |
|---|---|---|
| Start | 2 | 0 |
| Guess | 2×3 + 0 = 6 | same guess, 6 |
| Gradient | −24 | −8 |
| Nudge: old − 0.05 × gradient | 2 − 0.05×(−24) = **3.2** | 0 − 0.05×(−8) = **0.4** |

The guess 6 is too low (target 10), so both numbers get pushed UP.

---

## 5. TinyWriter: the whole model in one class

`TinyWriter(9, 2, 3)` takes the IDs of a sentence and returns **9 scores per word**, one for every word in the vocabulary.

- **`__init__`** runs ONCE when you write `TinyWriter(9, 2, 3)`. It builds every tool and stores it on `self`.
- **`forward`** runs EVERY time you write `model(ids, position_list)`. It only USES the tools, in order.
- `super().__init__()` runs the parent's (`nn.Module`) setup first. That builds the empty keeping place (`_modules`, `_parameters`) so every later `self.name = tool` has somewhere to be filed.

| Name | Value in `TinyWriter(9, 2, 3)` | Role |
|---|---|---|
| `vocab_size` | 9 | the number of different words |
| `d_model` | 2 | numbers on ONE word's line |
| `hidden` | 3 | only inside the Block's feed-forward |

**`forward`, following the sentence "the cat sleeps" (IDs [0, 1, 2]):**

| # | Piece | Shape in → out |
|---|---|---|
| 1 | `self.embeddings(ids)` (the lookup) | [3] → [3, 2] |
| 2 | `x + position_list` | [3, 2] → [3, 2] |
| 3 | Block 1 | [3, 2] → [3, 2] |
| 4 | Block 2 | [3, 2] → [3, 2] |
| 5 | `self.output_layer(x)` | [3, 2] → **[3, 9]** |
| 6 | softmax, `dim=-1` (turns each line of 9 scores into shares that add to 1) | [3, 9] → [3, 9] |

Following ONE word ("cat", ID 1, made-up embedding row): [2.0, −1.0] + position [0.8415, 0.5403] = [2.8415, −0.4597], then through the Blocks, then 2 numbers in → 9 scores out.

For generating, only the LAST word's line of 9 scores matters: it is the guess for the word after "sleeps".

**The three-part structure of almost every model file:**
1. Imports and the blueprints (classes)
2. Inside each class: `__init__` builds the tools once, `forward` uses them in order
3. The bottom: build the model, call it, print your detectors

---

## 6. The order check (the exercise that did not work)

The correct orders, for reference:

**The whole path:** lookup → add position list → Block 1 → Block 2 → output layer → softmax.
**Inside one Block:** masked attention → add-back 1 → layer norm 1 → feed-forward → add-back 2 → layer norm 2.

Your answers matched 3 of 6 spots on the whole path and 1 of 6 inside the Block. Two tests that catch it without memorizing:
- **Shape test:** each OUT must be a shape the next piece accepts. The output layer changes each line from 2 numbers to 9, so every piece that expects 2 numbers per line must run BEFORE it.
- **Add-back test:** an add-back is `x + F(x)`, so the piece it belongs to must already have run above it.

You said this method is not working for you, and that is fine. We switched back to your Day 144 method: **the program is written, you type it into VS Code, run it, and explain what happens inside.** You are right that AI will write most syntax, so you do not need to memorize it. What stays with you is READING code and spotting the odd line out, like your Day 199 quiet bug.

---

## 7. Your first error today (reading a traceback)

```
TypeError: softmax(): argument 'input' (position 1) must be Tensor, not Linear
```

| Half | Text | Meaning |
|---|---|---|
| 1 | `must be Tensor` | softmax wants **numbers** |
| 2 | `not Linear` | it was handed a **tool** |

**Traceback test:** the error shows the line where the wrong thing was **used**; the line that **made** it can sit above. Line 55 (softmax) was only where it broke. The cause is in `forward`: one line returns the tool itself, where the other lines call the tool on data. Compare `x = block(x)` with the line that sets `scores`.

**Everything before that line ran**, including both Blocks, `nn.ModuleList`, and the call `model(ids, position_list)`. One line out of about 50 is left to fix.

---

## 8. Scoreboard

**Wins**
- Grid counts right every time; Linear total on new numbers right on the second try.
- You asked where the bias values come from, and it was the right question.
- You caught that the question gave no bias numbers (the tool builds the bias automatically).
- You typed about 50 lines of a full transformer writer and ran it.

**Still open (not failures)**
- The bias COUNT: one more cold check next stream.
- Tool vs data: the grid uses the numbers in the tool's BRACKETS, not the data's shape.
- Calling a tool: `self.something(x)` runs the tool; `self.something` alone is just the tool.

---

## 9. Formal phrasing (after the plain explanation)

"`nn.Linear(5, 8)` applies a learned affine transformation to the last dimension, mapping [6, 5] to [6, 8], with 40 weights and 8 biases, 48 parameters in total."

"TinyWriter is a decoder-only transformer: token embedding plus positional encoding, a stack of N Blocks, and a linear projection to vocabulary logits."

| Formal words | Plain words |
|---|---|
| learned affine transformation | multiply by the grid, then add the bias, both changed by the nudge step |
| last dimension | the numbers in ONE word's line |
| weights | the Linear GRID (NOT the attention WEIGHT, the share that adds to 1) |
| biases | the add-on list, one number per output spot |
| parameters | the learnable numbers |
| token embedding | the lookup |
| positional encoding | the position list, added after the lookup |
| vocabulary logits | the 9 scores per word |

---

## 10. Next stream (Day 203)

1. Fix the one `scores` line yourself, rerun, and send code and output. Expect shape `torch.Size([3, 9])`, three sums near 1.0, and a learnable-number count you will check by hand.
2. Explain what `forward` did to the shape at each of the 5 steps (your Day 144 goal: what happens inside when it runs).
3. One cold check on the Linear bias count with new numbers.
4. Step 5 closes when the model runs with the right shape and count. Then **2 steps remain** (6 and 7).

**Files today:** `TinyWriter_Step5.py` (typed, ran, one line left to fix). The shuffled `TinyWriter_Fix_It_Step5.py` was posted but not typed.
