# Day 141 (Session 36) — LSTM Gates: Forget Gate, Input Gate, Combining the Halves

**Topic:** LSTMs (concept only, no code run today)
**Stopped because:** tired (honest stop, respected)
**Next stream:** Day 142

---

## What got CLOSED today

### 1. Forget gate: landed in ONE explain-first pass (fresh brain, hardest part first)
- The balance is `c_prev` (e.g. 8.0). Every step the network asks: "how much of the old balance do I keep?"
- The forget gate reads **two** inputs: `x_t` (x = 1) and `h_prev` (h = 2). It does NOT read `c_prev`.
- Weighted sum: 1 x 0.5 = 0.5, 2 x 0.4 = 0.8, sum = 1.3. Sigmoid(1.3) = ~0.79.
- Gate output = **`keep` = 0.79** (a fraction). Above 0.5 = mostly KEPT. 79% kept, 21% forgotten.
- Leftover = `c_prev x keep` = 8.0 x 0.79 = **6.32** (a number, not a percentage).
- Why it matters: the gate's weights are LEARNED, so the network can choose when to remember and when to clear.
- Formal phrasing: *"The forget gate is a sigmoid layer that takes the current input and the previous hidden state and outputs a value between 0 and 1 that scales how much of the previous cell state is retained."*
- Verified answer: the gate took in the input (x = 1) and the hidden state (h = 2), and gave out `keep = 0.79`. Leftover = `c_prev x keep`.

### 2. Input gate: needed a rebuild, then landed
- **Candidate** = tanh(weighted sum of `x_t` and `h_prev`, with its own separate weights). Example: 1 x 0.6 + 2 x 0.4 = 1.4, tanh(1.4) = ~0.89.
- tanh is used for the candidate because it can be **negative**: a proposed deposit OR a withdrawal. Sigmoid (0 to 1) can never go negative.
- **Input gate** = a second sigmoid = a fraction of the candidate to let in.
- **Note** = input gate x candidate. Example: 0.25 x 0.89 = ~0.22. With gate = 0.5: 0.89 x 0.5 = **0.445**. With gate = 0.1: 0.89 x 0.1 = **0.089**.
- Key idea that landed: **the input gate is the forget gate's trick, aimed at the new deposit instead of the old balance.**
- Formal phrasing: *"The input gate is a sigmoid layer that scales a tanh-computed candidate vector before it is added to the cell state."*

### 3. Combining the two halves
- **c_t = (c_prev x keep) + (input gate x candidate)** = leftover + note.
- Verified with his own numbers: c_prev = 8.0, keep = 0.79, candidate = 0.89, input gate = 0.1
  - Note = 0.089
  - Leftover = 6.32
  - c_t = **6.409**. All correct and correctly labeled.
- Sanity check habit: 6.409 < 8.0 makes sense because the forget gate removed 1.68 and the input gate added only 0.089.
- Formal phrasing: *"The new cell state is the previous cell state scaled by the forget gate, plus the candidate scaled by the input gate."*

---

## Labels to keep straight (the repeating gap)
| Word | What it is | Example |
|---|---|---|
| keep | OUTPUT of the forget gate (a fraction) | 0.79 |
| leftover | RESULT after multiplying: c_prev x keep | 6.32 |
| input gate output | a fraction (the dial) | 0.25, 0.5, or 0.1 |
| candidate | the proposed deposit (from tanh) | 0.89 |
| note | RESULT after multiplying: input gate x candidate | 0.22 / 0.445 / 0.089 |
| c_t | new balance = leftover + note | 6.409 |

**Gate output = the fraction. Result = what you get after multiplying the fraction by something.**

---

## Slips today (all traced, none hidden)
- Called the gate's output "leftover" instead of `keep`. Corrected, then answered right.
- Said a -0.7 candidate makes the balance **negative**. Wrong: it's a withdrawal, so 6.32 + (-0.7) = **5.62**, still positive. (Sigmoid half of that answer was correct.)
- Said the forget gate "tells us how much memory we kept." Corrected: it outputs the FRACTION to keep; the kept amount is the leftover.
- Used 0.6 (a **weight** from the candidate, w_xc) as the input gate's fraction and called it `keep`. The question had said 0.5.
- Pulled 0.25 from my example table instead of the 0.5 given in the question. Rule: **when a question hands you numbers, those numbers win over any example on screen.** Both of these were partly my fault: the table sat right above the question.
- Skipped a check question once ("move on"); the slips showed the gap, so the check was folded into the next step.

## Wins worth keeping
- Asked for the hardest concept FIRST while fresh. It worked: forget gate landed in a single pass.
- Said honestly "I did not understand the question" and asked what "the multiplication" meant. Good question: it exposed the gate-output vs result mix-up.
- Asked "why does the table say 0.22 and not 0.445?" Real catch of a source of confusion.
- Named both gate inputs (x and h) without dropping `h_prev` (a Day 140 weak spot).

---

## Still OPEN
1. **Output gate**: how `h` is produced from `c`. (He was about to be asked if he knows it or needs it from scratch.)
2. **One full LSTM step** with real numbers, every gate end to end.
3. Quick re-check: why tanh for the candidate, sigmoid for the gates (he got "sigmoid has no negatives" but missed what a negative candidate does).
4. Re-check: forget gate reads TWO inputs; above 0.5 = mostly kept (stated again today, not formally re-tested).
5. Unverified from earlier: the 99-step figures (0.99 -> ~0.37, 0.9 -> ~0.00003, 0.5 -> ~1.6e-30).

## Syntax batch (after theory closes)
1. 99-pass for loop (multipliers 0.5, 0.9, 0.99, print once after the loop)
2. Build `nn.LSTM` (brand-new, ask first)
3. Forward pass + output shapes (predict first; the return has an extra state beyond the RNN's `(output, h_n)`)
4. Full LSTM training loop + fixed-vs-varying data checkpoint

---

## Standing rules (unchanged)
- Copyright-free resources only. Nothing sourced yet; everything so far is hand-made toy numbers and random tensors.
- Stream safety: flag anything that shouldn't be on screen before it appears.
- Terminal commands approved before running. Python files in VS Code need no approval.

**Stream title for next time:** `LSTMs (Day 142/365) | AI Engineering for 365 Days [Horizontal Stream]`
