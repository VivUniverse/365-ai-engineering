# Day 143 (Session 38) — One Full LSTM Step on Real Numbers

**Series:** AI Engineering for 365 Days | **Phase 3:** Deep Learning | **Topic:** LSTMs | **Date:** 2026-10-04
**Type of session:** Concept only, no code run. Ended at your one-hour working limit.

---

## 1. What you did today

You ran **one complete LSTM step by hand**, all 5 stages, on one set of numbers, in bank-account language. You also found and fixed your own bugs using calculator screenshots.

**Your starting numbers (the same for the whole step):**

| Name | Value | What it is |
|---|---|---|
| x_t | 2 | the new input |
| h_prev | 1 | what the last step handed out |
| c_prev | 5.0 | the old balance (what it remembers) |

---

## 2. Words and labels (the label system we settled on)

| Label | Meaning | Examples from today |
|---|---|---|
| **Weighted sum** | the two products added up; goes **INTO** a sigmoid or tanh | 1, 0.8, 0.7, 0.45 |
| **FRACTION** | the number a **sigmoid gate** hands out (between 0 and 1) | 0.73, 0.67, 0.61 |
| **candidate** | the number **tanh** hands out (can be negative): the proposed deposit | 0.66 |
| **RESULT** | anything **we compute** with a fraction | 3.65, 0.4422, 4.0922, 0.60939, 73% |

**The test for any label: who produced the number?** A gate (sigmoid) made a FRACTION. We made a RESULT by multiplying or adding afterwards.

> Watch out: "gate OUTPUT" and "OUTPUT gate" sounded like the same thing and caused a mix-up today. That's why the label is now **FRACTION**. The **output gate** is only the third gate, in Stage 5.

---

## 3. The five stages: formulas, your numbers, your answers

(The sigmoid and tanh values come from the functions themselves, so you can't derive them by hand.)

| Stage | Formula | Your working | Value | Label |
|---|---|---|---|---|
| **1. Forget gate** | `f_t = sigmoid(W_xf·x_t + W_hf·h_prev + b_f)` | 0.3×2 = 0.6, 0.4×1 = 0.4, sum = 1, sigmoid(1) | **0.73** (keep) | FRACTION |
| | `leftover = c_prev × f_t` | 5.0 × 0.73 | **3.65** | RESULT |
| | `kept % = f_t × 100` | 0.73 × 100 | **73%** kept, **27%** forgotten | RESULT |
| **2. Candidate** | `candidate = tanh(W_xc·x_t + W_hc·h_prev + b_c)` | 0.35×2 = 0.7, 0.1×1 = 0.1, sum = 0.8, tanh(0.8) | **0.66** | candidate |
| **3. Input gate** | `i_t = sigmoid(W_xi·x_t + W_hi·h_prev + b_i)` | 0.25×2 = 0.5, 0.2×1 = 0.2, sum = 0.7, sigmoid(0.7) | **0.67** | FRACTION |
| | `note = i_t × candidate` | 0.67 × 0.66 | **0.4422** | RESULT |
| **4. Update the balance** | `c_t = leftover + note` (= `(c_prev × f_t) + (i_t × candidate)`) | 3.65 + 0.4422 | **4.0922** | RESULT |
| **5. Output gate** | `o_t = sigmoid(W_xo·x_t + W_ho·h_prev + b_o)` | 0.15×2 = 0.3, 0.15×1 = 0.15, sum = 0.45, sigmoid(0.45) | **0.61** | FRACTION |
| | `h_t = o_t × tanh(c_t)` | 0.61 × tanh(4.0922) = 0.61 × 0.999 | **0.60939** | RESULT |

**What comes out of the step:** `c_t = 4.0922` and `h_t = 0.60939`. They become `c_prev` and `h_prev` for the next step.

**You do NOT need to memorize these formulas.** `nn.LSTM` runs them. Each formula is arithmetic you already did, written as symbols.

---

## 4. What you learned (in plain words)

1. **The weighted sum goes in, the squash comes out.** The weighted sum is not the gate's output. The sigmoid (or tanh) turns it into the output.
2. **All three gates use sigmoid.** A gate hands out a *fraction of what you had*, so it must sit between 0 and 1. **Only the candidate uses tanh**, because a deposit can be negative.
3. **Why a tanh gate would break things.** Imagine a "keep" of -0.5 with c_prev = 6.0: leftover = -3. The balance turned negative just from "keeping". The sign is the real break, not only the shrinking. You reasoned part of this yourself: a gate fraction doesn't need to be negative.
4. **Leftover and note are combined by ADDING.** Both are amounts that belong in the account. Multiplying two decimals shrinks the answer (your 1.61403 was 3.65 × 0.4422), and a deposit should push the balance *above* 3.65, never below.
5. **Why c_t (4.0922) is below c_prev (5.0):** Stage 1 took away 1.35 (5.0 → 3.65), and Stage 3 gave back only 0.4422. It took more than it gave.
6. **The output gate never changes c_t.** tanh squashes a **COPY** of c_t. The balance itself stays untouched and becomes c_prev next step.
7. **tanh saturation (Day 139) showed up for real:** tanh(4.0922) ≈ 0.999, so h_t (0.60939) landed right next to the fraction 0.61.
8. **Two ideas that carry straight into transformers:**
   - "weighted sum + bias, then squash"
   - "a fraction decides how much gets through"

---

## 5. Bugs and slips (your own tracing, nothing handed over)

| Where | What happened | How it got fixed |
|---|---|---|
| Stage 1 | Called the weighted sum (1) the gate output. Skipped the sigmoid. | Pointed at Formula 1: the sum sits *inside* a sigmoid. Redid it. |
| Stage 1 | Called 0.73 a "result" and asked "why though?" (a real question) | Answer: who produced it. The sigmoid made 0.73. We made 3.65 and 73%. |
| Stage 1 | Said the output gate made a forget-gate fraction; said the forget gate uses tanh | Output gate is Stage 5. All gates use sigmoid. (My "gate OUTPUT" wording added to the confusion.) |
| Stage 3 | Called the note an "output" | The note is a RESULT. We multiplied it. |
| Stage 4 | c_t = 1.61403 (multiplied leftover × note) | You asked for every symbol's value, then used calculator screenshots. Found the **×** should be **+**. Got 4.0922. |
| Stage 5 | First tried 0.45 × 0.61 (weighted sum × fraction) | Traced it: h_t = o_t × tanh(c_t), so 0.61 × 0.999 = 0.60939. |

**Good habits that showed up:**
- Asking for formulas and all the numbers in one place when you hadn't memorized them.
- Mapping each symbol to its number before trusting a formula.
- Showing arithmetic as calculator screenshots to avoid typos (fine for numbers; labels still need to be typed).
- The sanity check: "is my answer bigger or smaller than it should be?" caught the 1.61403 bug.
- Typing every label correctly in Stage 5. The label gap is closing.

---

## 6. Where we stopped, and what's open

- **Honest stop at one hour, respected.** One hour is your working limit on new material.
- **Open item: the stress test (not answered yet).** Different numbers, with a NEGATIVE candidate:
  - c_prev = 2.0, forget gate FRACTION = 0.8, candidate = -0.9, input gate FRACTION = 0.3
  - Find the leftover, the note, and c_t. Label each. Say whether c_t is above or below the leftover, and why.
  - You said you understood the theory, so this goes at the top of the next stream as a short warm-up while you're fresh.
- **Older loose ends:** Day 139's "1.8" slip was never re-confirmed. The 99-step figures (0.99 → ~0.37, 0.9 → ~0.00003, 0.5 → ~1.6e-30) haven't been verified by you yet. The 99-pass loop will check them for real.

---

## 7. Next stream (Day 144): the syntax batch

1. Motivating opener, trigger phrase, quick recap of the 5-stage step.
2. Stress-test warm-up (above).
3. **Big batch of syntax reps:**
   - the 99-pass `for` loop (multipliers 0.5, 0.9, 0.99)
   - `nn.LSTM` construction (brand new, so we ask first)
   - forward pass and output shapes (predict first; an LSTM returns extra state compared with the RNN's `(output, h_n)`)
   - the full LSTM training loop, with the fixed-vs-varying data check
4. Then Phase 3 moves toward the transformer architecture. Project 3 (transformer from scratch) is the real project of this phase.

**Remember:** 99 steps is 99 multiplications. This is exactly the problem the LSTM's cell state was built to solve.
