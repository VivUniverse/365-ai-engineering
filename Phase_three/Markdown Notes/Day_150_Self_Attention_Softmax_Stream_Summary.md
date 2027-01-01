# Day 150: Self-Attention, Turning Raw Scores into Weights (Softmax)

**Category:** Phase 3 → The Transformer Architecture → Self-Attention (pipeline step 3)
**Today's work:** by hand and with Windows Calculator. No code files were typed or run today.

---

## 1. Teaching method reset
You asked to go back to **explanation, then question**. That is how today ran: one idea explained, then a short written question to check it.

## 2. Quick recap
- **6-piece transformer map:** self-attention → query/key/value → multi-head → positional encoding → encoder-decoder → modern improvements (Flash Attention, KV caching, MoE).
- **Softmax:** results are between 0 **and** they add up to 1.
- **Loss:** -ln of the probability given to the correct class. Parked, returns in Project 3.

## 3. The pipeline, and where we are
| Step | What happens | Status |
|---|---|---|
| 1 | Words are number lists | done |
| 2 | Dot products give RAW SCORES (6, 4, 2) | done |
| **3** | **RAW SCORES become WEIGHTS** | **today** |
| 4 | WEIGHT x VALUE, then add = NEW VALUE | known |

## 4. Why raw scores can't be the weights
Bank sentence: river VALUE 1.0, sat 5.0, watched 5.0, raw scores 6, 4, 2.
Mixing with raw scores: 6 x 1.0 + 4 x 5.0 + 2 x 5.0 = **36**. The VALUEs only run from 1.0 to 5.0, so 36 is nonsense.
**Rule:** weights must **add to 1**, so the mix lands between the smallest and largest VALUE.

## 5. Fix part 1: divide by the total
Total of 6, 4, 2 = 12. Weights: 6/12 = **0.5**, 4/12 = **0.333**, 2/12 = **0.167** (they add to 1).
Grade analogy: exam 50% + homework 30% + quiz 20% = 100%.

| word | WEIGHT | VALUE | CONTRIBUTION |
|---|---|---|---|
| river | 0.5 | 1.0 | 0.5 |
| sat | 0.333 | 5.0 | 1.667 |
| watched | 0.167 | 5.0 | 0.833 |
| | | **NEW VALUE** | **3.0** |

You got **3.0**, between 1.0 and 5.0 ✔ (your shortcut: 2.5 + 0.5).

## 6. Fix part 2: why e^x
Dividing by the total breaks when a score is negative. **EXAMPLE ONLY:** raw [5, -2, 1] → weights 1.25, -0.5, 0.25. Those add to 1, but they are nonsense weights.
We need every score turned **positive** without changing the order. That is the job of **e^x**.

| x | -2 | -1 | 0 | 1 | 2 |
|---|---|---|---|---|---|
| e^x | 0.135 | 0.368 | 1 | 2.718 | 7.389 |

- Always positive, even for negative x.
- A bigger x gives a bigger result, so the order is kept.
- **Correction:** e^x means e (about 2.718) **multiplied by itself x times**, not e times x. e^2 = 2.718 x 2.718 = 7.389. For negative x it divides instead: e^-1 = 1 ÷ 2.718 = 0.368.

**Your explanation (correct):** dividing by the raw total gives nonsense when a score is negative, and e^x makes every score positive.

## 7. The bank sentence, softmax step by step
| word | RAW SCORE | e^RAW SCORE |
|---|---|---|
| river | 6 | 403.43 |
| sat | 4 | 54.60 |
| watched | 2 | 7.389 |
| **total** | | **465.42** |

**Your weights:**
| word | WEIGHT |
|---|---|
| river | 0.86675 |
| sat | 0.1173 |
| watched | 0.0159 |

The three add to 0.99993, which is about 1. **Why not exactly 1:** for river you divided by 465.45 instead of 465.42 (typo). Fix that and the sum is 1.
River has the biggest WEIGHT, as it should (biggest e^ value).

**Formal wording for what you just did (mapped to your numbers):**
*"Softmax exponentiates each logit, then normalizes by the sum of the exponentials."*
- "exponentiates each logit" = e^6, e^4, e^2
- "normalizes by the sum" = divide each by 465.42
- result = weights that are positive, between 0 and 1, and add to 1

## 8. Calculator skill unlocked
In Windows Calculator, Scientific mode, the eˣ function is hidden:
- Press **2nd**, then the **ln** key becomes **eˣ**; or
- Press **e**, then **xʸ**, then the exponent, then **=**.

You ran e^6 yourself: **403.4287...** ✔ (matches 403.43).

## 9. Corrections to remember
1. e^x = e multiplied by itself x times (not e times x).
2. Name the **column** (RAW SCORE, WEIGHT, VALUE, CONTRIBUTION, NEW VALUE), not just the word.
3. Check the number you divide by (465.42, not 465.45).
4. After softmax, the weights must add to 1. You verified this yourself.

## 10. Left for next stream
1. Re-divide river's e^ value by 465.42 and check the three weights add to 1.
2. **Predict:** river has the biggest WEIGHT and VALUE 1.0, so is NEW VALUE nearer 1.0 or nearer 3.0? Why?
3. Fill the CONTRIBUTION table (WEIGHT x VALUE) and add for NEW VALUE. Name each column.

**After that:** type and run the softmax code (given next stream) → run Self_attention_one.py → query/key/value, one piece at a time.

**Parked from Day 149 (your call):** trace and fix `probability[0,0]`, the prediction for scores [[0.5, 3.0, 1.0]], and the optional "dial loop".
