# Day 151: Self-Attention, Finishing Softmax (Stream Summary)

**Series:** AI Engineering for 365 Days
**Category:** Phase 3 → The Transformer Architecture → Self-Attention
**Stopped because:** tired. That is an honest stop, not a gap. Next stream is Day 152.

---

## 1. Where we started (recap)

On Day 150 you rebuilt softmax from school-grade percentages. The BANK example, with three words:

| Word | VALUE | RAW SCORE (logit) |
|---|---|---|
| river | 1.0 | 6 |
| sat | 5.0 | 4 |
| watched | 5.0 | 2 |

You had already run e^x on each RAW SCORE: 403.43, 54.60, 7.389, with a total of 465.42.

---

## 2. What you did today

### Step A: Confirmed how e^x works
- Your words: *"e multiplied by itself x times."* **Correct.**
- Tighter wording: e^x is **x copies of e multiplied together**. e² is two copies of e with one × between them.
- Your screenshot (2.718 × 2.718 = 7.387524) vs the button (7.389) is a **rounding gap**. You typed 2.718, but real e is 2.71828…

### Step B: Finished the BANK table with the calculator

| Word | e^ of RAW SCORE | WEIGHT (÷ 465.42) | VALUE | CONTRIBUTION (VALUE × WEIGHT) |
|---|---|---|---|---|
| river | 403.43 | 0.8668 | 1.0 | 0.8668 |
| sat | 54.60 | 0.1173 | 5.0 | 0.5865 |
| watched | 7.389 | 0.0159 | 5.0 | 0.0795 |
| **Total** | **465.42** | **≈ 1.0000** | | **NEW VALUE = 1.5328** |

- You caught and fixed your own typo (**465.45 → 465.42**) by re-checking the top line of the screenshot.
- You corrected a **chopped** digit (0.0158) to the **properly rounded** one (0.0159).
- Your prediction, **NEW VALUE nearer 1.0**, was right.

### Step C: Learned the names
- **WEIGHT**: how much of bank's attention each word gets. The WEIGHTs add to 1.
- **CONTRIBUTION**: VALUE × WEIGHT, how much one word adds to the mix.
- **NEW VALUE**: the sum of the CONTRIBUTIONs, what bank becomes after mixing.
- You worked out the add-on yourself: *"sum all the contributions and the summed result is the new value."* **Correct.**

### The whole chain, with the softmax boundary

```
RAW SCORE → [ softmax: exponentiate, then normalize ] → WEIGHT → × VALUE → CONTRIBUTION → add up → NEW VALUE
```

Softmax ends the moment the WEIGHTs add to 1.

---

## 3. Softmax, clean version to read

Softmax takes river's RAW SCORE (logit) of 6 and exponentiates it, so e^6 = 403.43. It does the same to sat (54.60) and watched (7.389). It then **adds** the three exponentials to get 465.42 and divides river's 403.43 by that sum. The result is 0.8668, river's WEIGHT, and the three WEIGHTs add to 1.

**Formal line:** *"Softmax exponentiates each logit, then normalizes by the sum of the exponentials."*

| Formal words | What you did |
|---|---|
| logit | the RAW SCORE (6, 4, 2) |
| exponentiates each | e^x on each one (403.43, 54.60, 7.389) |
| the sum of the exponentials | the total, 465.42 |
| normalizes by | divide each exponential by that total, so the results add to 1 |

---

## 4. Corrections from today (read these once)

1. **Softmax SUMS the exponentials. It never multiplies them.** (403.43 + 54.60 + 7.389 = 465.42.)
2. **Exponent vs exponential.** The exponent is the 6. The exponential is what e^6 produces, 403.43.
3. **Softmax stops at the WEIGHT.** The × VALUE and the adding-up come after it.
4. **Why NEW VALUE lands near 1.0.** The reason is **not** "the numbers won't be greater than 1." The real reason is that NEW VALUE is a mix of the VALUEs, so it must land between 1.0 and 5.0. It lands near 1.0 because river's WEIGHT (0.87) times its VALUE (1.0) supplies most of the mix.
5. **The word "value" collides with the VALUE column.** The numbers you divided were the exponentials, not the VALUEs. (1 ÷ 11 = 0.09, not 0.8668.)
6. **Naming collision on "weight."**
   - **Weights inside layers** (MLP, RNN) are stored in the model, and the optimizer nudges them after loss and backward.
   - The **attention WEIGHT** is computed fresh from RAW SCORES. Nobody stores it and nobody nudges it. What gets trained to *produce* those RAW SCORES comes with query/key/value, later.
7. **Habits to keep:** check the top line of every calculator screenshot, round (don't chop) when you type, and type the sum check yourself.

---

## 5. Where you are on the roadmap

**The Transformer Architecture has 5 subcategories:**
1. Read the paper (off-stream, your choice)
2. **Self-attention and multi-head attention** ← you are here
3. Positional encoding
4. Encoder-decoder
5. Modern improvements (Flash Attention, KV caching, MoE)

**To finish subcategory 2, 4 steps remain:**
1. Softmax in code (you type and run it)
2. `Self_attention_one.py` and the dot product in code
3. Query/key/value
4. Multi-head

After that: positional encoding, encoder-decoder, modern improvements, then the Dataset class gap-fill, then **Project 3**.

---

## 6. Next stream (Day 152)

- **First question:** have you seen `torch.softmax` and its `dim` argument before, or should it be taught from scratch? (Left unanswered when you stopped.)
- Quick recap, then you type the softmax code, predict first, and send your real output.
- Expect the computer's last digit to differ slightly from your calculator results. It carries more decimals than the rounded WEIGHTs you typed, which is the same kind of rounding gap as 2.718 vs e.

**Before going live:** decide whether your Windows user-folder path (visible in the terminal prompt and tracebacks) is okay to show. Keep `.env` files and tokens off screen.

Rest up. You worked through a real hurdle today.
