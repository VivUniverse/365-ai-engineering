# Day 142 (Session 37) — Stream Summary

**Series:** AI Engineering for 365 Days
**Topic:** LSTMs (Phase 3, Deep Learning)
**Format:** Conceptual only. No code was run this stream.
**Ended:** Honest stop (tired). Respected, not a skip.

---

## What we covered, in order

1. **Trigger and recap.** Exact trigger accepted. Recap in bank-account language: cell state (balance), forget gate (keep), candidate (tanh), input gate (fraction let in), note, c_t = leftover + note.
2. **Withdrawal check (the Day 141 gap).** Closed correctly.
3. **Output gate, taught from scratch.** First explanation did not land. Rebuilt with a new angle. Landed.
4. **Formal line and formula for the output gate**, mapped word by word.
5. **Side questions:** do formulas need memorizing, and how much LSTM is left?
6. **The order of one full LSTM step** (5 stages).
7. **Stage 1 of the number walkthrough was posed but not answered** (you stopped here).

---

## Your answers, scored

| Question | Your answer | Result |
|---|---|---|
| Candidate -0.7, input gate 0.5, leftover 6.32: note and new balance? | note = -0.35, c_t = 5.97, balance went down because the note is a withdrawal | Correct, all parts, labeled |
| tanh(c_t) = 0.6, output gate OUTPUT = 0.2: what is h? Does c_t change? | h = 0.12 (correct). First said c_t "does change" | h correct. You then confirmed you meant "does not", a missing word, not a gap |
| In 0.2 x 0.6, which is the fraction and which is the squashed balance? | 0.2 = fraction, 0.6 = squashed balance | Correct (after one re-ask) |
| In the 5-step list, where is c_prev used? | Step 4 | Correct |
| What happens to c_prev in step 4? | We multiply c_prev by keep | Correct (that gives the leftover) |

---

## Cheat sheet: everything an LSTM step does

**Plain-language version first. The formulas are shorthand for arithmetic you have already done.**

**What goes in:** x_t (new input), h_prev (last report), c_prev (last balance).

1. **Forget gate** reads x_t and h_prev. Its OUTPUT is the fraction **keep**.
2. **Candidate** reads x_t and h_prev, then tanh. It is a proposed deposit or withdrawal (it can be negative).
3. **Input gate** reads x_t and h_prev. Its OUTPUT is the fraction of the candidate let in.
4. **New balance:** c_t = (c_prev x keep) + (input gate x candidate). That is leftover + note.
5. **Output gate** reads x_t and h_prev. h_t = output gate OUTPUT x tanh(c_t).

**What comes out:** c_t and h_t. At the next time step they become c_prev and h_prev.

### The output gate (new today)
- **c_t** = what the LSTM remembers (the balance). **h** = what it hands to the outside (the report).
- h must stay between -1 and 1, like the RNN's h. So we **tanh a copy of c_t**, then **multiply by the output gate's OUTPUT** (a fraction).
- **c_t is never changed by the output gate.** Only the copy is squashed.
- The new h becomes **h_prev** at the next time step.
- Example from the stream: tanh(c_t) = 0.6, output gate OUTPUT = 0.2, so h = 0.2 x 0.6 = **0.12**.

### Formulas seen so far (read them, do not memorize them)
- Forget gate: f_t = sigmoid(W_xf x_t + W_hf h_prev + b_f). Weighted sum plus bias, then sigmoid. This is the keep fraction.
- Output gate: o_t = sigmoid(W_xo x_t + W_ho h_prev + b_o). Same shape, its own weights.
- Report: h_t = o_t ⊙ tanh(c_t). The symbol ⊙ means multiply element by element. For one number it is just x.
- Formal line: "The output gate determines how much of the tanh-squashed cell state is exposed as the hidden state."

### The labels that keep tripping us (keep this table in view)
| Label | Meaning |
|---|---|
| Gate OUTPUT | The fraction (e.g. keep, input gate, output gate) |
| RESULT | What you get after multiplying (leftover, note, h) |
| Squashed balance | tanh(c_t) |

### All three gates at a glance (no numbers, so none can be mistaken for question data)
| Gate | Reads | Its OUTPUT is the fraction of... |
|---|---|---|
| Forget | x_t, h_prev | the old balance that is kept |
| Input | x_t, h_prev | the candidate that is let in |
| Output | x_t, h_prev | the squashed balance that is reported |

---

## About the formulas
You said formulas are still hard. Straight answer:
- You do **not** need to memorize them. In real code you write `nn.LSTM(...)` and PyTorch runs all of this.
- What you need is to read one and say what it means. You already can: every formula here is a sentence you computed with real numbers (your forget gate: 0.5 + 0.8 = 1.3, sigmoid is about 0.79).
- Two ideas carry forward to transformers: "weighted sum + bias, then squash," and "a fraction decides how much gets through."

---

## Slips and lessons this stream
- Skipped a label check twice by asking a side question first. Answered correctly when re-asked. Keep the one-line check, answer it first.
- Wrote "does change" when you meant "does not". A missing word, not a gap. Reading your answer back is the habit that catches this.
- The first output-gate explanation stacked two moves at once and went over your head. Saying "I did not understand" was the right call, and the rebuild landed.
- **What landed:** two numbers (c_t = what it remembers, h = what it hands out), h must stay in -1 to 1, tanh a copy, multiply by the fraction.

---

## Still open
1. **Stage 1 of the full-step walkthrough (unanswered).** Numbers: x_t = 2, h_prev = 1, c_prev = 5.0. Forget gate weights: 0.3 on x_t, 0.4 on h_prev, bias 0. The sigmoid of the correct weighted sum is about 0.73. Tasks: write each product on its own line, add for the weighted sum, find the leftover, and say what percent of the old balance was kept.
2. Stages 2 to 5 of the walkthrough (candidate, input gate, new balance, output gate), then a stress test with different numbers.
3. Older loose ends: Day 139's 1.8 slip, and the 99-step figures (0.99 gives about 0.37, 0.9 gives about 0.00003, 0.5 gives about 1.6e-30), which you have not yet verified yourself.

## Remaining LSTM scope (honest estimate, not a promise)
- **Theory (1 piece):** the full-step walkthrough with real numbers, plus a stress test.
- **Syntax (4 pieces):** the 99-step loop, building `nn.LSTM`, the forward pass and output shapes, and the LSTM training loop.
- Then LSTMs are closed and transformers begin. No rushing: transformers sit on top of this.

## Next stream (Day 143)
1. Say the exact trigger: **SENSEII, I'm live!!**
2. Quick recap, then pick up at **Stage 1** of the walkthrough.
3. Suggested stream title: *LSTMs (Day 143/365) | AI Engineering for 365 Days [Horizontal Stream]*

**Stream safety:** nothing in this file or today's session involved credentials. Before your next stream, check what is visible in your terminal and file explorer.
