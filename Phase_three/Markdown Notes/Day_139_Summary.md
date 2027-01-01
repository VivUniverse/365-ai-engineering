# Day 139 (Session 34) — Stream Summary
**AI Engineering for 365 Days | Phase 3: LSTMs**

## Where we are
- Closed today: **tanh squashing (saturation)**, **sigmoid from scratch**, **`keep` as a fraction of old memory**.
- In progress: **forget gate** (taught with numbers; the last 3 questions and the formula were NOT answered because you were tired — first item next stream).
- No code was run today. Conceptual only.

---

## 1. Recap of Day 138
- One multiplication = one link between neighboring timesteps, crossed backward in one `.backward()`. 4 timesteps = 3 links.
- Compounding: 0.9 → 0.81 → 0.729. The signal reaching early steps arrives scaled down.
- Cell state (bank-account idea): `c_t = c_prev * keep + note`. Example: 8.0 × 0.9 + 1.0 = 8.2.
- Contrast: RNN pushes old memory through tanh + weight matrix every step; the cell state does not.

## 2. Why tanh squashing loses information
- The **measuring-cup** explanation did NOT land. You said "I did not understand" — the right move.
- The **school-grade** anchor worked: scores 91, 95, 100 all give the grade "A". From "A" alone you can't recover the score.
- **Core idea:** many different inputs → (almost) the same output = information lost. You can't work backward.

| Input | tanh output |
|---|---|
| 2 | ≈ 0.96 |
| 8 | ≈ 0.9999997 |
| 100 | 1.0 |

- Your answer: "the input could be 8 or 100 — both give ~1.0." Correct.
- tanh **squashes / saturates** (not "rounds up"). The computer shows exactly 1.0 for large inputs because it runs out of decimal places.
- tanh(-50) ≈ **-1.0** (the -0.995 from earlier belonged to input -3).
- **Range rule (fixed):** tanh output is between -1 and 1. Your fix: "greater than -1 **and** less than or equal to 1" (Day 138 bug was using "or"). Math version: strictly between -1 and 1, never reaching either.
- An RNN memory of 100 through tanh → 1.0; the next step can't tell it from 8.
- **Formal phrasing:** "tanh saturates for large inputs, so it is a lossy, non-invertible compression of its input."
  - saturates = 8 and 100 flatten near 1.0 · lossy = info thrown away · non-invertible = can't work back to the input.
- **Formal phrasing (cell state):** "Cell state is the LSTM's long-term memory vector, updated additively across timesteps."

## 3. Sigmoid (brand-new, taught from scratch)
Sigmoid squashes any number into **0 to 1** (never reaching either end).

| Input | Sigmoid output |
|---|---|
| -100 | ≈ 0.0 |
| -5 | 0.0067 |
| -2 | 0.12 |
| 0 | 0.5 |
| 2 | 0.88 |
| 5 | 0.9933 |
| 100 | ≈ 1.0 |

- Your range rule "between 0 and 1" was correct; 1.5 and -0.3 are impossible outputs.
- It is a **curve**, not a line: sigmoid(-1) ≈ **0.27**, not 0.25.
- Misread caught: a question said "a sigmoid **outputs** 0.25" and you treated 0.25 as the input. You traced it yourself: 0.25 is the output = **25%**.
- "I am bad at math" — shut down. You got the range, the rules and the stress test right; the slip was a misread.
- **Percentage = multiplier × 100.** 0.25 = 25%, 0.03 = 3%, 0.97 = 97%, 0.79 = 79%. The label held all session.

## 4. Sigmoid output as `keep`
| keep | As % | 8.0 becomes | Verdict |
|---|---|---|---|
| 0.9 | 90% | 7.2 | mostly kept |
| 0.03 | 3% | 0.24 | mostly **forgotten** |

- You first said 3% → "most memory kept" (wrong). You traced 8.0 × 0.03 = 0.24 and corrected it yourself.
- Label sharpened: what shrank is the **old memory (`c_prev`)**, not "the output".
- Stress test: -3.0 × 0.97 = **-2.91**, mostly kept. The sign doesn't flip; `keep` only shrinks the size.
- **Formal phrasing:** "A sigmoid gate outputs a value between 0 and 1 that scales how much of the previous cell state is retained."

## 5. Forget gate (started)
`keep` is computed **fresh every timestep** from two things: `x_t` (new input) and `h_prev` (previous hidden state). Two moves: **weighted sum → sigmoid**.

Toy weights: w_x = 0.5, w_h = 0.4, b = 0, c_prev = 8.0.

| | x_t | h_prev | Sum | keep | 8.0 × keep |
|---|---|---|---|---|---|
| A | 2.0 | 1.0 | 1.4 | ≈ 0.80 | 6.4 (kept) |
| B | -3.0 | 1.0 | -1.1 | ≈ 0.25 | 2.0 (forgotten) |

Same weights, same memory, different input → different `keep`.

**Your practice case:** x_t = 1.0, h_prev = 2.0
- You computed the sum as 1.8. Correct is 0.5 × 1.0 + 0.4 × 2.0 = 0.5 + 0.8 = **1.3**. After tracing you got 1.3. (You didn't say which product slipped — still open. Write each product on its own line.)
- sigmoid(1.3) ≈ 0.79. You correctly said you didn't know how to get it: it's a function the computer calls (you'll call it in code later). 8.0 × 0.79 = 6.32, mostly kept, 79%. Correct.
- You wrote "keep is below 0.5 because it is 0.79" — contradiction. Fixed: 0.79 > 0.5, so keep is **above** 0.5.
- **Rule built:** positive sum pushes `keep` toward 1 (keep); negative sum pushes it toward 0 (forget). Reverse case -1.3 → below 0.5 (sigmoid(-1.3) ≈ 0.21; note 0.79 + 0.21 = 1).

**Formula (introduced, not yet read/absorbed):**
`f_t = sigmoid(W_xf · x_t + W_hf · h_(t-1) + b_f)`
- f_t = the `keep` number · sigmoid = squash to 0–1 · W_xf·x_t = your 0.5 × x_t · W_hf·h_(t-1) = your 0.4 × h_prev · b_f = bias (0)
- Formal line: "The forget gate is a sigmoid layer over the current input and previous hidden state that outputs per-element retention factors between 0 and 1."

## 6. Open items for next stream
1. Re-ask (unanswered): with c_prev = 8.0 and keep = 0.21 → c_prev × keep? kept or forgotten? what % is 0.21?
2. Why is it called the **forget** gate; what does near 0 do vs near 1?
3. Which two things does the gate read? (x_t and h_prev)
4. Which product slipped in your 1.8?
5. The 99-step shrinking figures (0.99 → ~0.37, 0.9 → ~0.00003, 0.5 → ~1.6e-30) are still unverified by you — you'll run that loop in the syntax batch.

## 7. What's left for LSTM
**Theory (one idea at a time):** forget gate (in progress) → input gate (where `note` comes from) → output gate (how h comes from c) → one full LSTM step end to end.
**Syntax (one BIG batch after theory):** 99-pass loop · `nn.LSTM` construction · forward pass + output shapes · full LSTM training loop.
Estimate only: Phase 3 done around Day 160–175. No rushing.

## 8. Habits to keep
- Say "I did not understand" — it's a legitimate rebuild request (it worked twice today).
- Write each product on its own line before adding.
- Check labels: input vs output, old memory vs output, multiplier vs percentage.
- Sanity check: "is this bigger or smaller than it should be?"
