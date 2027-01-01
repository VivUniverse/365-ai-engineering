# Day 203 Stream Summary: Step 5 Closed, Cross-Entropy Refresher, and ln

**Series:** AI Engineering for 365 Days
**Path:** Phase 3 → Project 3 (generate) → Step 5 (CLOSED) → Step 6 (training loop, opened)
**Day number:** 203 (matches the record)

---

## 1. Where Things Stand

| Item | Status |
|---|---|
| Project 3 | 7 steps, **5 closed, 2 remaining** |
| Step 5 (stack the Blocks + output layer) | **CLOSED today** |
| Step 6 (training loop) | Opened. Category 1 closed, Category 2 in progress |
| Step 7 (generate text) | Not started |
| Estimate for Project 3 | about 3 to 5 more streams (an estimate; steps are the reliable unit) |

Step 6 categories: (1) widen d_model 2 → 4 (**closed by decision**), (2) loss on a whole sentence + teacher forcing (**in progress**), (3) training data: the shift + DataLoader (reused), (4) the four steps in code (reused), (5) run many rounds and read the falling loss. Step 7 has 3 categories.

---

## 2. Step 5 Closed: TinyWriter Runs

**The one bug you fixed yourself:** `scores = self.output_layer` returned the TOOL (a Linear). Adding `(x)` calls the tool on the data.

```python
def forward(self, ids, position_list):
    x = self.embeddings(ids)
    x = x + position_list
    for block in self.blocks:
        x = block(x)
    scores = self.output_layer(x)
    return scores
```

**Your question about the "two parameters":** `d_model` and `vocab_size` go into the brackets ONCE, in `__init__`, when the tool is BUILT. In `forward` you feed DATA (`x`). Touching test: the tool's FIRST number (2) must equal the data's LAST number (2).

**Why `x` changes so many times:** `x` is one name holding the latest numbers; each line's OUT is the next line's IN. Adding temporary print lines inside `forward` gave you the visual aid.

**Your real output:**

| Printed value | Result |
|---|---|
| scores shape | torch.Size([3, 9]) |
| softmax sums | [1.0000, 1.0000, 1.0000] |
| learnable count | 131 |
| lookup rows | [[1.9269, 1.4873], [-0.4974, 0.4396], [-0.7581, 1.0783]] |
| after position list | [[1.9269, 2.4873], [0.3441, 0.9799], [0.1512, 0.6622]] |
| after both Blocks | [[1, -1], [1, -1], [-1, 1]] |

Hand check of the position step: 1.9269 + 0.0 = 1.9269 and 1.4873 + 1.0 = 2.4873.

**Why 131:** two Blocks 86 (43 each) + embedding TABLE 9 × 2 = 18 + output layer Linear(2,9) = 18 + 9 = 27. The position list is fixed, so it is not counted.

**Observation from your own output:** rows 0 and 1 leaving the Blocks are identical, so their score rows are identical. Layer norm on 2 numbers leaves only two patterns, [1, -1] or [-1, 1]. Decision (you left it to Claude): **d_model becomes 4** in the rewrite. The count of 131 will change then and gets recomputed with the rule.

**Free note:** `torch.tensor(model(...))` printed a UserWarning. It cuts the numbers off from their gradient trail, and the backward step needs that trail. First fix in Step 6: `scores = model(ids, position_list)`.

---

## 3. Step 6 Opened: The Four Steps and the Error Step

Your practice loops and the transformer loop are the same four steps. Only step 2's formula changes.

| Step | Day 185 practice loop (w 2, b 0, input 3, target 10, nudge size 0.05) | TinyWriter |
|---|---|---|
| 1. forward pass (guess step) | 2 × 3 + 0 = 6 | `model(ids, position_list)` gives scores |
| 2. loss (error step) | (10 − 6)² = 16 | **cross-entropy** (new formula) |
| 3. backward pass (gradient step) | gradient w −24, b −8 | same, reaches every learnable number |
| 4. optimizer step (nudge step) | w 2 → 3.2, b 0 → 0.4 | same |

### Cross-entropy for ONE spot (refresher, scores [2, 1, 3], right word ID 1)

| Stage | What happens | Real numbers |
|---|---|---|
| 1 | raw scores for ONE spot | [2, 1, 3] |
| 2 | e to the power of each score | 7.389, 2.718, 20.086 |
| 3 | add, divide each by the total (softmax) | total 30.193 → shares 0.2447, 0.0900, 0.6652 |
| 4 | pick the RIGHT word's share | ID 1 → 0.0900 |
| 5 | −ln of that share = the error number | 2.4076 |
| 6 | several spots: average their errors | e.g. 2.4076 and 1.4076 → 1.9076 |

| Right word's share | Error = −ln(share) |
|---|---|
| 1.00 | 0 |
| 0.80 | 0.2231 |
| 0.50 | 0.6931 |
| 0.05 | 2.9957 |
| 0.01 | 4.6052 |

**Three laws:**
1. No ceiling: the error is 0 at share 1.0 and grows without limit as the share heads to 0.
2. Feed RAW scores to `nn.CrossEntropyLoss` (it does stages 2 and 3 inside). Feeding shares softmaxes twice: it runs but gives wrong numbers.
3. The target is the right word's ID (a whole number), not a list of 9 shares.

**Formal phrasing:** *cross-entropy loss is the negative log-likelihood of the correct class under the softmax distribution, averaged over examples.* (negative = the minus sign; log = ln; likelihood of the correct class = the right word's share; softmax distribution = the shares; averaged over examples = stage 6.)

### Side question: why shares added to 0.9999

A viewer noticed the three printed shares add to 0.9999. Your diagnosis (rounding) was right.

| Word | Real share | Shown (4 decimals) |
|---|---|---|
| ID 0 | 0.244728 | 0.2447 |
| ID 1 | 0.090031 | 0.0900 |
| ID 2 | 0.665241 | 0.6652 |
| Sum | 1.000000 | 0.9999 |

TEST: off by about 0.0001 with 4 decimals = rounding. Off by a lot = a bug (like the dim=0 run with row sums 0.8396, 1.9119, 0.2485).

### New word: ln (taught from scratch)

You named it as the one foggy part. **ln is the UNDO of "e to the power":** it answers "e to WHAT power gives this number?" (Note: LR = learning rate is a different thing.)

| e to the power | gives | ln of that number |
|---|---|---|
| 0 | 1 | 0 |
| 1 | 2.718 | 1 |
| 2 | 7.389 | 2 |
| −1 | 0.3679 | −1 |
| −2 | 0.1353 | −2 |

- ln of any number between 0 and 1 is NEGATIVE; flip the sign and you have the error number.
- Why ln, not "1 minus the share": shares 0.05 and 0.01 would give 0.95 and 0.99 (almost the same); ln gives 2.9957 and 4.6052, so confident wrong answers are punished hard.
- Calculator: use `ln`, NOT `log` (log is base 10). You checked ln(0.5) = −0.6931. That is **not "negative zero"**: the 0 before the dot is the whole-number part, and the number is a bit less than 1 below zero.
- Formal: *the natural logarithm of x is the power to which e must be raised to obtain x.*

### One sentence makes several error numbers

"the cat sleeps" = IDs [0, 1, 2] → input [0, 1], target [1, 2]. The model gives a line of 9 scores for EACH spot, so scores [2, 9] and target [2]. Each spot is its own little quiz, and the loss is the average.

EXAMPLE ONLY (shares made up): spot 0 gives 0.50 → 0.6931; spot 1 gives 0.20 → 1.6094; average (0.6931 + 1.6094) / 2 = 1.1513. That ONE number goes into the backward pass, exactly where the 16 sat.

---

## 4. Your Answers Today

| Question | Your answer | Verdict |
|---|---|---|
| Model A (share 0.80) vs Model B (0.05): bigger error? | Model B, small share on the right word means a bigger error | **Right**, with the right reason |
| Calculator part (two error numbers) | "I do not know how" | Fine; ln taught from scratch afterwards |
| Which part of the table is foggy? | "negative ln" | Named exactly; taught |
| ln(0.5) on the calculator | −0.6931 (heard as "negative zero") | Right number; reading corrected |
| Why 0.9999? | Rounding | **Right** |

---

## 5. Open Items

- **Unanswered:** "the frog jumps" = IDs [0, 5, 6]. (1) Write the input list and the target list using the shift. (2) The model gave the right word a share of 0.25 at spot 0 and 0.10 at spot 1: find both error numbers with `ln` and their average. Re-post fresh next stream.
- **Teacher forcing** not yet taught by name (comes right after the frog check).
- One cold check owed on the nn.Linear bias count (new numbers).
- Rewrite TinyWriter with d_model 4 (4-number position rows) and recompute the count; fix the `torch.tensor(model(...))` line.

---

## 6. New Words From Today

| Word | Plain meaning |
|---|---|
| loss | the error step: guess + target in, ONE error number out |
| target | the hidden right answer |
| shares | scores after softmax (they add to 1) |
| cross-entropy loss | the error formula for picking a word (−ln of the right word's share) |
| ln | the undo of "e to the power" |
| spot | one position in a sentence (one line of scores, one little quiz) |
