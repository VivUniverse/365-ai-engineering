# Day 140 (Session 35): LSTMs, Forget Gate Rebuilt, Input Gate Introduced

**Topic:** LSTM gates (concept only, no code run today)
**Ended:** Tired; asked for the input gate to be re-explained next stream.

---

## What We Worked On

### 1. Opening
- Trigger said correctly: "SENSEII, I'm live!!"
- Recap of Day 139: tanh saturation (grade anchor), sigmoid squashes to 0-1, sigmoid output = fraction kept, forget gate = weighted sum of x_t and h_prev through sigmoid.
- You said the forget gate concept did not land and that you did not remember the Day 139 practice problem. Both are legitimate; the forget gate was rebuilt from scratch.

### 2. Forget gate rebuild
- **Detective-novel sticky-note anchor** (a note holding 10.0; keep = 0.1 for a new case, 0.9 for the same case). It explained why keep changes, but it did not stick (you "kinda forgot the story" by the next message).
- **Bank-account anchor** ($20 x 0.5 = $10) is what landed for the leftover vs percentage distinction. It has now worked twice (Day 138 and Day 140).

### 3. The big confusion: keep vs leftover vs percentage
You asked a good question: "Why is 1.0 90% forgotten and not 100%? Isn't 0.9 90% forgotten?" This was the real gap. Resolved with three separate things:

| Thing | What it is | Example (c_prev = 10.0, keep = 0.3) |
|---|---|---|
| keep | fraction that survives | 0.3 |
| leftover | c_prev x keep, a number | 3.0 |
| kept % | keep x 100 | 30% |
| forgotten % | 100 - kept % | 70% |

Rule: **kept % = keep x 100, then forgotten % = 100 - kept %.** The product is what is left, not what was erased.

### 4. Your results today
| Problem | Your answer | Status |
|---|---|---|
| c_prev = 8.0, keep = 0.21, c_prev x keep | 1.68 | Correct |
| Is 1.68 mostly kept or forgotten? | "mostly kept", then "168% forgotten" | Wrong twice. Leftover was confused with percentage. |
| Same problem, final | 79% forgotten, mostly forgotten | Correct |
| x = 1, h = 2, w_x = 0.5, w_h = 0.4, sum | 1.2, then 1.3 | Fixed. The slip: you added the weight 0.4 instead of the product 0.5. A label mixup, not a concept gap. |
| c_prev = 10.0, keep = 0.3: kept % | 30% | Correct |
| Same: forgotten % | 99.7 (from 100 - 0.3), then 70% | Fixed. Mixed a percent with a fraction. |
| Same: leftover | 3.0 | Correct |

Good moment: you caught the slip yourself and traced the 0.4 back to w_h. You also asked "what is the note?" when the term confused you. That is exactly the right move; it was my jargon.

### 5. Forget gate formula (shown, partly absorbed)
**f_t = sigmoid( W_xf . x_t + W_hf . h_(t-1) + b_f )**, matched to your numbers:
- W_xf . x_t = 0.5 x 1 = 0.5
- W_hf . h_(t-1) = 0.4 x 2 = 0.8
- b_f = 0, so sum = 1.3, and sigmoid(1.3) is about 0.79
- f_t = keep (79% kept, 21% forgotten)

**Correction given:** the gate reads **x_t and h_prev** (two inputs). The output is **keep (f_t)**. c_prev is used afterward, when multiplied by keep.

Two slips from your last answers, explained but not yet re-checked by you:
1. You named only x as an input. The second input is h_prev.
2. Keep above 0.5 means most memory is **kept**, not lost. Direction was right, meaning was backwards.

### 6. Input gate (explained, NOT yet absorbed)
You asked for explanations first rather than being asked to explain. The input gate was given that way:
- Update: **c_t = c_prev x keep + note**. The forget gate handles the first half; the input gate handles **note**.
- **Candidate:** weighted sum of x_t and h_prev through **tanh**. Example: tanh(1.4) is about 0.89 (the proposed deposit). tanh because it can be negative.
- **Input gate:** a second sigmoid decides how much of the candidate gets in. Example: sigmoid(-1.1) is about 0.25.
- **note = 0.25 x 0.89 = about 0.22**
- With keep about 0.80: 8.0 x 0.80 = 6.4, so **c_t = 6.4 + 0.22 = 6.62**
- Formal line: *"The input gate is a sigmoid layer that scales a tanh-computed candidate vector before it is added to the cell state."*
  - "tanh-computed candidate" = the 0.89 proposal
  - "sigmoid layer that scales" = the 0.25 dial
  - "added to the cell state" = the + 0.22
- Unanswered: why does the candidate use tanh while the gate uses sigmoid?
- You were too tired to take it in. **Plan: re-explain it fresh next stream.**

---

## Formal Lines Given (Cumulative)
- "tanh saturates for large inputs, so it is a lossy, non-invertible compression of its input." (Day 139)
- "cell state is the LSTM's long-term memory vector, updated additively across timesteps." (Day 139)
- "A sigmoid gate outputs a value between 0 and 1 that scales how much of the previous cell state is retained." (Day 139)
- "The forget gate is a sigmoid layer over the current input and previous hidden state that outputs per-element retention factors between 0 and 1." (Day 139)
- "The input gate is a sigmoid layer that scales a tanh-computed candidate vector before it is added to the cell state." (Day 140)

---

## What Is Left for LSTMs
**Theory (3 ideas):** input gate (re-explain), output gate (how h comes from c), one full LSTM step end to end.
**Syntax batch (4 blocks):** 99-step loop, `nn.LSTM` construction, forward pass + output shapes, full LSTM training loop.

Then Phase 3 moves on toward the Transformer, which is the real destination.

---

## Open Items
- Input gate: re-explain from the top (explanation first, one short confirming question).
- Forget gate: quick re-anchor that the gate reads **two** things (x_t, h_prev), and that keep above 0.5 means mostly **kept**.
- Day 139 carry-over: which product slipped in your 1.8 (never confirmed), and the 99-step figures (0.99 -> about 0.37, 0.9 -> about 0.00003, 0.5 -> about 1.6e-30), which you have not run yet.
- Written confirmation of the tanh-vs-sigmoid question.

## Notes for Next Stream
- You learn best when the explanation comes first and a short check follows.
- Numbers go **inside** the question. Do not refer back to "the problem" without its values.
- Avoid jargon like "the note"; say "the stored number (c_prev)" or "the balance."
- Bank-account anchor works; detective anchor did not stick.
- Honest tiredness is respected. Stopping tired was the right call.
