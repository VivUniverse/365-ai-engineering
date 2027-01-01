# Confusion Matrices, Precision, Recall, and F1

## Why Accuracy Alone Isn't Enough

A model can score 98% accuracy and still be useless. Classic trap: a disease with 2% prevalence, and a model that just always predicts "healthy." It's right 98% of the time — but it misses **every single real case**, all of them landing as False Negatives. Accuracy hides this completely. That's the whole motivation for everything below.

## The Confusion Matrix (4 Boxes)

Every prediction a classifier makes falls into exactly one of four boxes:

| | Predicted Positive | Predicted Negative |
|---|---|---|
| **Actually Positive** | True Positive (TP) | False Negative (FN) |
| **Actually Negative** | False Positive (FP) | True Negative (TN) |

**Label-reading rule:**
- **Second word** (Positive/Negative) = what the model **predicted**
- **First word** (True/False) = whether that prediction was **correct**

**Two-step method for labeling any single case (use this, don't guess the whole label at once):**
1. What did the model predict — Positive or Negative?
2. Was that prediction correct or wrong — True or False?
3. Combine the two answers into the final label.

## `accuracy_score`

```python
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, predictions)
```
Position-by-position match count ÷ total. Same underlying idea as manually checking `train_test_split` output.

**Full pipeline chain:** `train_test_split` (splits data) → `.fit()` (model learns) → `.predict()` (model guesses) → `accuracy_score()` (compares guesses to real `y_test`) → one number.

## Real-World Stakes: Why "Which Error Is Worse" Depends on Context

- **Spam filter:** a False Negative (real scam lands in your inbox, undetected) is worse than a False Positive (real email sits in spam folder — annoying, but you'll find it).
- **Disease screening:** a False Negative (sick person told "healthy," gets no treatment, disease progresses untreated) is worse than a False Positive (healthy person scared, then cleared on follow-up).

**The pattern:** a False Negative isn't just "a wrong answer" — it's a wrong answer that gets *trusted*. Something that needed attention slips through labeled "safe," and because nobody suspects it, nobody acts on it.

This is exactly why **one single metric isn't enough** — if FP and FN don't cost the same in a given situation, a metric that treats them as equally bad can't capture that. This is the reason Precision and Recall exist as two separate numbers.

## Precision vs. Recall

**Precision = TP / (TP + FP)**
Asks: *"Of everything I flagged as Positive, how many actually were?"*
Punished by False Positives. Both TP and FP live in the same **column** — what was *predicted* Positive. Precision judges the flagged group.

**Recall = TP / (TP + FN)**
Asks: *"Of everything that was ACTUALLY Positive, how many did I catch?"*
Punished by False Negatives. Both TP and FN live in the same **row** — what was *actually* Positive. Recall judges the truly-positive group.

**Rule of thumb:** care most about not missing real cases → optimize **Recall**. Care most about not raising false alarms → optimize **Precision**.

## F1 Score

**F1 = 2 × (Precision × Recall) / (Precision + Recall)**

A single blended number so you don't have to eyeball two separate scores. **Critical property: F1 gets dragged toward the WEAKER of the two scores, on purpose.** It punishes imbalance — a model can't hide a bad Precision behind a great Recall (or vice versa) and still get a great F1.

Example: Precision = 0.5, Recall = 0.8 → F1 = 0.615 (closer to the low score, 0.5, not the high one).

## Worked Example (hand-verified against real code)

10-entry dataset, labels `"positive"` / `"negative"`:

Confusion matrix tallied by hand: **TP = 3, TN = 2, FN = 3, FP = 2**

- Precision = 3 / (3 + 2) = **0.6**
- Recall = 3 / (3 + 3) = **0.5**
- F1 = 2 × (0.6 × 0.5) / (0.6 + 0.5) = **0.545**

**Reading the result correctly:** F1 (0.545) sits closer to Recall (0.5) than Precision (0.6) because Recall is the *weaker* score — F1 is being dragged down toward it, not "praising" whichever number it's near. This model's real weakness is Recall: it's missing more true positives (higher FN rate) than it's falsely flagging.

## Real Code — `precision_score`, `recall_score`, `f1_score`

```python
from sklearn.metrics import precision_score, recall_score, f1_score

precision = precision_score(y_test, predictions, pos_label="positive")
recall = recall_score(y_test, predictions, pos_label="positive")
f1 = f1_score(y_test, predictions, pos_label="positive")
```

Same calling pattern as `accuracy_score`: **(real answers, model's guesses)**.

**Important gotcha:** sklearn defaults to treating the label `1` as "Positive." If your labels are strings (like `"positive"`/`"negative"`) instead of `0`/`1`, you'll hit:

```
ValueError: pos_label=1 is not a valid label. It should be one of ['negative' 'positive']
```

Fix: explicitly pass `pos_label="positive"` (or whichever string is your actual positive class) to all three functions.

**Verified:** hand-calculated Precision (0.6), Recall (0.5), and F1 (0.5454...) matched real terminal output exactly.

## Status

✅ Confusion Matrices, Precision, Recall, F1 — **FULLY COMPLETE**

**Next up:** ROC curves and AUC (connects back to Logistic Regression's 50% decision threshold), then the formal pass on Overfitting/Underfitting/Regularization — closing out Model Evaluation and Phase 2 entirely.
