# Model Evaluation — Train/Test Split

## The Core Problem

Every model you've built so far gets trained on data. If you also *test* it using
that same data, you have no way to tell the difference between:

- A model that actually learned the real underlying pattern
- A model that just **memorized** the training data (including its noise and coincidences)

Grading yourself with the answer key already in hand always looks like 100% — even
if you didn't actually learn anything. Models have the exact same failure mode.

## The Fix: Split Before You Train

Split your full dataset into two separate chunks **before** any training happens:

- **Training chunk** — the model learns from this. Weights, splits, boundaries — all
  adjusted based on this data only.
- **Test chunk** — the model never sees this during training. It's locked away until
  the very end, then used once to grade the model on data it has never encountered.

If the model performs well on the test chunk, that's real evidence it learned the
actual pattern — not just memorized answers.

## Diagnosing a Model From the Train/Test Gap

Once you have two separate scores (train accuracy vs. test accuracy), the *gap*
between them tells you what's actually going on:

| Train score | Test score | Diagnosis |
|---|---|---|
| High | Low | **Overfitting** — model memorized noise/coincidences in training data; doesn't generalize |
| Low | Low | **Underfitting** — model is too weak/simple to capture the real pattern at all (a capability ceiling, not a memorization issue) |
| High | High | **Good fit** — the target. The model learned the real, generalizable pattern |

Without a train/test split, you only ever see **one number** — and one number can't
tell you which of these three situations you're in.

### Overfitting vs. Underfitting — the key distinction

- **Overfitting**: high train score, low test score. The model fit training data
  *too well*, including quirks that don't exist in new data. (This is the same
  problem Ridge Regression's penalty term was built to fight — huge, extreme
  weights chasing a training-data coincidence.)
- **Underfitting**: low train score AND low test score. Not a memorization problem —
  the model literally lacks the capacity to represent the pattern. Example: trying
  to fit a straight line through clearly curved data. No amount of training data
  fixes this; the model shape itself is too simple.

## The Code

```python
from sklearn.model_selection import train_test_split

X = [[9], [12], [18], [21], [25], [30], [40], [90]]
y = ['fail', 'fail', 'fail', 'fail', 'pass', 'pass', 'pass', 'pass']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

- **Input:** the full `X` (features) and `y` (labels) — unsplit.
- **Output:** FOUR objects — `X_train`, `X_test`, `y_train`, `y_test`.
- **`test_size=0.2`** — 20% of rows go to test, 80% to train. (0.2–0.25 are common
  defaults in practice.) Row counts are computed as `total × test_size`, then
  **rounded** to the nearest whole row (e.g. 8 rows × 0.2 = 1.6 → rounds to 2).
- **`random_state=42`** — same role as in Random Forests: seeds the randomness so
  the split is reproducible across reruns instead of changing every time.

## The Pairing Guarantee

`train_test_split` does **not** shuffle `X` and `y` independently. It selects a set
of row **positions**, then pulls those same positions from both `X` and `y` together —
like a deck of two-sided index cards where both sides always travel together when
the deck is shuffled and dealt.

This means: whatever row ends up in `X_test`, its correct original label is
guaranteed to be at the same position in `y_test`. Verified directly against real
output:

```python
X_test = [[12], [30]]
y_test = ['fail', 'pass']
```

`12` was originally at index 1 in `X` (`y[1] = 'fail'`) — matches. `30` was
originally at index 5 in `X` (`y[5] = 'pass'`) — matches. Pairing survives the split.

## Key Distinction Worth Remembering

`y_test` is **not** a prediction — it's the real, true answer key that already
existed before any model touched the data. "Predictions" is the word for what the
*model* outputs later, after training, when asked to guess on data it hasn't seen.
Don't conflate the two — this distinction becomes load-bearing in confusion matrices,
where you compare real `y_test` against the model's predicted values side by side.

## Status: FULLY COMPLETE
Confirmed zero prior exposure before teaching. Concept, math (row-count prediction),
and pairing logic all independently verified against real code and real terminal
output, not just accepted on faith.
