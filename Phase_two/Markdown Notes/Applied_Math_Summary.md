# Phase 2 — Applied Math (COMPLETE)
### AI Engineering for 365 Days

**Status:** ✅ All three Applied Math sub-topics fully covered. Next up: Classical ML with Scikit-Learn.

---

## 1. Linear Algebra

**Vectors vs. Matrices**
- A **vector** = a single row of features (e.g., one house's data: size, bedrooms, age)
- A **matrix** = multiple vectors stacked together (many houses at once)

**Dot Product** — `np.dot()`
- Multiply matching positions together, then sum everything into one number
- This is how a model combines multiple features into a single prediction

**Matrix × Vector**
- Doing the dot product once per row = batched predictions for many rows at once
- This is how a model predicts on an entire dataset in one operation instead of looping

**Shape-Mismatch Errors**
- A `ValueError` happens when the dimensions of two arrays don't line up correctly for the operation
- Learned to read the error message to figure out *which* shapes were expected vs. given

**Eigenvectors** *(recognition-level only)*
- A vector that keeps pointing in the same direction, just gets scaled (stretched/shrunk) by a transformation
- Landed via a spinning-basketball / spin-axis analogy
- Not expected to explain from scratch yet — this solidifies later during PCA

---

## 2. Calculus

**Derivative**
- A small nudge to a number, then checking whether the error grows or shrinks
- Landed via pure arithmetic trial-and-error (house-price example) — **not** the hillside/slope framing, which explicitly didn't work

**Partial Derivative**
- Same idea as a derivative, but nudging **one weight at a time** when there are several weights to consider

**Gradient**
- The bundle of *all* the individual nudge-directions, combined into one vector
- Same "one-vs-many" relationship as dot-product-to-matrix-multiplication

**Chain Rule**
- Tracing an effect through multiple linked steps, multiplying the effect along the way
- Landed via a gear-turning-gear analogy — **not** a geography-based one

**Verified understanding:** self-summarized gradient descent correctly, unprompted — *"it keeps doing trial and error to get the best possible result."*

**Note on retention:** confirmed at "makes sense now, in working memory, not yet long-term" — expected and fine. True retention builds later through Scikit-Learn training (this phase) and PyTorch backprop (Phase 3).

---

## 3. Probability & Statistics

**Basic Probability**
> Probability = (outcomes you want) / (total possible outcomes)

- Coin flip: 1/2 (50%)
- Rolling a specific number on a die: 1/6 (≈16.7%)
- Rolling an even number: 3/6 = 1/2 (50%) — counting a *group* of outcomes, not just one

**Independence**
- Past events don't affect future ones — a coin has no memory
- Each flip is a fresh 50/50 regardless of prior results (why "I'm due for heads" is a myth)

**Combining Independent Probabilities**
- To find the probability of multiple independent events **all** happening: **multiply** their individual probabilities
- Verified two ways (direct counting of outcomes, and the multiply rule) that 3 heads in a row = 1/2 × 1/2 × 1/2 = 12.5% — both methods agreed

**Bayes' Theorem**
> P(A | B) = [ P(B | A) × P(A) ] / P(B)

- A positive test result does **not** simply equal "you have the condition" — it must be weighed against how rare the condition is overall
- Worked example: a disease affecting 1% of people, tested with a 90%-accurate test
  - Out of 1,000 people: 10 actually sick, 990 actually healthy
  - True positives: 10 × 0.90 = 9
  - False positives: 990 × 0.10 = 99
  - Total positives: 9 + 99 = 108
  - **P(disease | positive test) = 9 / 108 ≈ 8%** — far lower than the test's 90% accuracy would suggest
- **Core insight:** rare condition + large healthy population → false positives pile up and drown out true positives, even with a "good" test
- **P(A)** = the *prior* — what you'd believe before any evidence

**Distributions**
- Instead of one outcome at a time, look at **all** possible outcomes and how likely each one is
- Proved by counting: with 3 coin flips, "exactly 1 head" (3/8 = 37.5%) is more likely than "all 3 heads" (1/8 = 12.5%)
- Extreme results are rare, middle-ground results are common — this shape is the **Normal (Gaussian) Distribution**
- Two numbers fully describe it:
  - **Mean** — the average, where the center of the distribution sits
  - **Standard Deviation** — how spread out the data is from the mean, independent of the mean itself
  - Example: two classrooms both averaging 80% can have wildly different standard deviations (tight cluster near 80 vs. scores ranging from 40 to 100)

---

## Where This Shows Up Next (Concrete, Not Vague)

1. **Naive Bayes** — an actual Scikit-Learn classification model that *is* Bayes' Theorem in code (e.g., spam detection)
2. **Model Evaluation** — error rates across predictions form a distribution; understanding "common near the middle, rare at the edges" is how you judge if a model's mistakes are normal or a red flag
3. **Every classifier's output** — models output probabilities ("92% chance this is spam"), not certainties
4. **Exploring a new dataset** — checking a dataset's distribution (mean + standard deviation) before training tells you if data is consistent or has wild outliers skewing things

---

## Pacing Note

Per the established philosophy: full exposure and coverage was the goal here, **not** deep mastery. Self-rated understanding after first pass: ~15% toward mastery — expected and appropriate at this stage. Reinforcement will come through re-encountering these same concepts in Scikit-Learn (this phase) and PyTorch (Phase 3), not through redrilling now.

---

**Next session starts:** Classical ML with Scikit-Learn — Regression, Classification, Clustering, PCA.
