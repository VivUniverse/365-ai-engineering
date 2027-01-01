# Day 200: Stacking Blocks, nn.ModuleList and the Output Layer (Stream Summary)

**Series:** AI Engineering for 365 Days | **Phase 3 → Project 3 (generate) → Step 5**
**Project 3 count:** 7 steps, 4 closed, **3 remaining** (Step 5 started, not closed).

DAY 200 DONE. Two hundred days of showing up. 🔥

---

## 1. Recap at the open (Block from Day 199)

`Block(2, 3)` (d_model 2, hidden 3): [3,2] in, [3,2] out. It builds 8 tools in `__init__`: 3 `nn.Linear` (Q, K, V), 2 `nn.Linear` (feed-forward), 1 `nn.ReLU()`, 2 `nn.LayerNorm(2)`. Seven hold learnable numbers; only ReLU holds nothing.

Masked softmax weights: [[1,0,0],[0.5,0.5,0],[0.1863,0.3072,0.5065]]. TEST: each line adds to 1, every spot above the diagonal is 0.

---

## 2. Where to keep many Blocks: `nn.ModuleList` (NEW, understood, not typed yet)

- You had never seen `nn.ModuleList` or `nn.Sequential`. Taught from scratch.
- `self.blocks = [Block(2,3), Block(2,3)]` (plain list): not an `nn.Module`, so `__setattr__` files nothing. The registry never hears about the Blocks. The nudge step reaches **0 of 86** learnable numbers.
- `self.blocks = nn.ModuleList([...])`: an `nn.Module`, so it is filed, and every Block inside is filed too.
- `nn.Sequential` is the sibling (registers tools and runs them in order). We will use `nn.ModuleList` plus a `for` loop so you can SEE the order.
- Your words: "a plain list hides Blocks from the registry." That was exactly right.
- Formal phrasing: "`nn.ModuleList` is an `nn.Module` container that registers every Block inside it, so `parameters()` includes all their learnable numbers."

---

## 3. Where the table numbers came from (counting learnable numbers)

You asked a great question: were 6, 9, 18 toy numbers? Only the SIZES were chosen (`Block(2, 3)`). Every count follows from one rule.

**RULE:** `nn.Linear(in, out)` = grid `[out, in]` (out × in numbers) + bias (out numbers) = **out × in + out**.
**TEST:** bias = the numbers in the OUTPUT line = the number of LINES in the grid.

| Tool | Grid | Bias | Total |
|---|---|---|---|
| `nn.Linear(2,2)` (one of Q, K, V) | 4 | 2 | 6 |
| `nn.Linear(2,3)` | 6 | 3 | 9 |
| `nn.Linear(3,2)` | 6 | 2 | 8 |
| `nn.LayerNorm(2)` | multiply list 2 | add list 2 | 4 |

One Block = 3×6 + 9 + 8 + 2×4 = **43**. Two Blocks = **86**.

Your checks:
- `nn.Linear(4,5)`: grid 20 right; you said bias 1 (wrong). Teacher-marks table fixed it: every output spot gets its own bonus, so bias 5, total **25**.
- `nn.Linear(3,7)`: 21 + 7 = **28**, right, with the right reason.

Teacher-marks table (scores [90,70], grid [[0.7,0.3],[0.4,0.6],[0.5,0.5]], bias [1,5,2]) gives [85,83,82]. The Linear "weight matrix" is NOT the attention WEIGHT.

---

## 4. How the stack runs: STACKING CLOSED

```python
for block in self.blocks:
    x = block(x)
```

- The OUT of Block 1 is the IN of Block 2, because shape in = shape out ([3,2] each time).
- Every Block builds its OWN tools: same code, different learnable numbers.
- Block 2 receiving [3,3] would give an error, since its `nn.Linear(2,2)` expects 2 numbers in each word's line.

Slips fixed:
1. Block 2 receives **[3,2]** (the data), not [2,2] (that is the grid INSIDE a tool). Ask: tool or data?
2. Nothing "flips back" after `q @ k.T`. `.T` is the ONLY flip; `@` never flips. The outer numbers decide the shape.
3. Touching numbers do not "cancel out": they are paired, multiplied and ADDED into one number ([1,2,3] with [4,5,6] = 4 + 10 + 18 = 32).

Day 196 numbers re-exposed: word 1 weights [0.9442, 0.0558, 0] on v [5,1], [2,6], [4,3] gives [4.8326, 1.2790].

New-number check (4 words × 6 numbers), all right: Block in [4,6], out [4,6]; `raw = q @ k.T` = [4,6] @ [6,4] = [4,4]; `weights @ v` = [4,4] @ [4,6] = [4,6].

Formal phrasing: "The decoder is a stack of N identical Blocks with separate parameters; each maps [words, d_model] to [words, d_model], so the output of Block i is the input of Block i+1."

---

## 5. The output layer (taught, check NOT yet answered)

After the last Block each word is a line of d_model numbers. The output layer is `nn.Linear(d_model, vocabulary size)`: one score for EVERY word in the numbered word list, then softmax (`dim=-1`) turns scores into shares that add to 1. The biggest share = the predicted next word. A Linear changes the numbers in each line, never the number of lines.

Hand example (vocabulary of 3, EXAMPLE ONLY): word line [3,1], grid [[1,1],[0,1],[2,0]], bias [-2,0,-3] gives scores [2,1,3]; shares [0.2447, 0.0900, 0.6652]; guess = word ID 2.

Open check (re-post next stream): data [4,5] into `nn.Linear(5,9)`.
- Your first try: shape 5,5 and 9 learnable numbers (not right). Your idea "1 learnable number per row" is actually the bias rule.
- Expected: out shape **[4,9]**; grid [9,5] = 45, bias 9, total **54**.

---

## 6. Other notes from today

- You tested dictation. Meaning came through clearly; code names get mangled by dictation (e.g. "cell.names", "n is a linear"), so type or spell code names.
- Word to fix: bias goes with the number of LINES in the grid = the OUTPUT line (not "column").
- You stopped exhausted: honored, no penalty.

---

## 7. Status

| Item | Status |
|---|---|
| Step 5: stacking | **CLOSED** |
| Step 5: `nn.ModuleList` | understood (logic), not typed |
| Step 5: output layer | taught, check pending |
| Step 5: fix-it program | not started |
| Step 6: training loop | remaining |
| Step 7: generate text | remaining |

**Next: Day 201.** Recap, re-teach the output-layer count on new numbers, then the Step 5 fix-it program (shuffled lines + blanks + one quiet bug, your Day 199 format).
