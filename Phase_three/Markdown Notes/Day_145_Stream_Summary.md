# Day 145 Stream Summary — AI Engineering for 365 Days

**Phase 3 · Transformer Architecture · Session 40 · concept only, no code written**

---

## 1. Where the stream started

- LSTM sub-category was CLOSED on Day 144. Roadmap order for the Transformer Architecture:
  1. Read "Attention Is All You Need" (2017)
  2. Self-attention and multi-head attention
  3. Positional encoding
  4. Encoder-decoder architecture
  5. Modern improvements (Flash Attention, KV caching, MoE)
  6. Project 3: basic transformer from scratch in PyTorch
- Plan: enter through the WHY (limits of RNN/LSTM), then self-attention. The paper is easier to read once the pieces are known.
- A 5-line LSTM recap was given. The two fresh-brain checks were **declined**: 40 days on RNN/LSTM is enough. The Day 144 loose ends were dropped by agreement.

---

## 2. Idea 1 — why transformers exist

EXAMPLE ONLY (4-word sentence):

```python
h, c = h_0, c_0
for t in range(4):                      # 4 words = 4 passes
    h, c = lstm_step(x[t], h, c)        # needs h and c from the pass before
```

- Your answer: "Python runs sequentially, so pass 3 runs before pass 4." **Half right.**
- Real reason: pass 4 needs the **h and c that pass 3 produced**. The output of one pass is the input of the next. The loop order is only a symptom. Even 1,000 computers side by side would still wait.
- A transformer removes that dependency: every word looks at every other word **at the same time**. The mechanism is called **attention**.
- You confirmed you had never heard of attention, so it was taught from zero.

---

## 3. Idea 2 — attention is a weighted mix

Grades anchor (weights add up to 1):

```python
final = 0.4*80 + 0.4*90 + 0.2*70    # = 32 + 36 + 14 = 82
```

**"the cat sat"** — "it" looks at all three words (each word reduced to one number):

| word | value | weight |
|---|---|---|
| the | 3.0 | 0.1 |
| cat | 9.0 | 0.6 |
| sat | 5.0 | 0.3 |

- Your contributions (calculator screenshots): 3.0 × 0.1 = 0.3, 9.0 × 0.6 = 5.4, 5.0 × 0.3 = 1.5. All correct.
- You stopped at three numbers; asked to add them. **New value for "it" = 7.2. Correct.**
- Said "between 3 and 9" without knowing why. Taught: the weights add up to 1, so all weight on "the" gives exactly 3.0 and all on "cat" gives exactly 9.0. Any split lands between. **A mix never goes above its biggest ingredient or below its smallest.**

### Terms from today

| term | meaning |
|---|---|
| VALUE | what a word offers (the number attached to it) |
| WEIGHT / attention weight | how much "it" listens to that word; the weights add up to 1 |
| CONTRIBUTION | value × weight, one per word |
| NEW VALUE | all contributions added together |

**Formal phrase, mapped:** "a weighted sum of the values using the attention weights" = multiply each value by its weight, then add.
**Self-check rule:** the column that adds up to 1 is the weight column.

---

## 4. Practice: "the dog ran"

| word | value | weight |
|---|---|---|
| the | 2.0 | 0.7 |
| dog | 8.0 | 0.2 |
| ran | 4.0 | 0.1 |

**Round 1:** said "dog" (took the biggest value for the biggest weight) and got 0.896, which sits outside the 2.0–8.0 range. Method sentence was right, number was wrong. You then said "I did not understand" and asked for a re-explanation with a real-world example. **That is a legitimate rebuild request.**

**Rebuild — movie ratings from friends** (EXAMPLE ONLY):

| friend | rating (VALUE) | trust (WEIGHT) |
|---|---|---|
| Ana | 4 | 0.5 |
| Ben | 9 | 0.3 |
| Cy | 6 | 0.2 |

4×0.5 + 9×0.3 + 6×0.2 = 2.0 + 2.7 + 1.2 = **5.9**. Ana matters most even though her rating is the lowest: you find the most-listened-to friend in the **weight** column. "it" is you, the other words are the friends.

**Round 2 (yours):**
- "the" is trusted most (weights 0.7 + 0.2 + 0.1 = 1). Correct.
- 2.0×0.7 = 1.4, 8.0×0.2 = 1.6, 4.0×0.1 = 0.4, total **3.4**. Correct.
- You ran the sanity check unprompted. Slip: you wrote "biggest = 4.0"; the real biggest value is 8.0 (dog).
- Your reasoning ("the heaviest weight pulls the result toward its value") is exactly right. Follow-up check: answered "the = biggest value, ran = smallest" from the **weight** column instead of the value column. Real values: biggest = dog 8.0, smallest = the 2.0.

**Trick for the habit:** question says "value" → cover the weight column. Question says "attention" or "trust" → cover the value column.

---

## 5. Copyright check on the 2017 paper

You raised it because you stream live. Findings:
- The paper carries a notice in which Google permits reproducing its **tables and figures**, with attribution, **solely for journalistic or scholarly works**. Sources: https://arxiv.org/pdf/1706.03762v6 and https://ar5iv.labs.arxiv.org/html/1706.03762
- That covers only tables and figures, only for that use. It says nothing about the paper's text. The licence terms for the text were not confirmed.
- Whether a live YouTube stream counts as "scholarly" is unclear (not legal advice).
- Approach: **nothing from the paper on screen** (no PDF, no figures, no pasted text). Ideas are explained in our own words, every diagram is redrawn from scratch, and you can read the paper privately off-stream.
- Everything so far on stream was invented numbers, so no copyright issue has occurred.

---

## 6. Slips log (traced or corrected)

1. Gave "Python runs sequentially" as the reason pass 4 waits (real reason: output of one pass is input of the next).
2. Stopped at three contributions without adding them.
3. **VALUE vs WEIGHT column swap — happened three times:** "cat because it has a weight of 9"; "dog" for the 0.7 weight; "biggest value" answered from weights.
4. 0.896 (outside the possible range). Not traced; replaced by a rebuild.
5. Biggest value called 4.0 (missed 8.0).
6. Did not know why a mix lands between smallest and biggest (now taught).

## 7. What worked

- Grades anchor and movie-ratings-from-friends anchor.
- Calculator screenshots for arithmetic.
- Unprompted sanity check on the range.
- Saying "I did not understand" and asking for a real-world example.
- Reasoning about weights pulling the result was correct in your own words.

---

## 8. Files

No code files today. Calculator screenshots only.

## 9. Open items and resume point (Day 146)

1. **Pending check (unanswered):** "the dog ran" table above. (a) Cover the weight column: biggest and smallest VALUE, each with its word and number. (b) One sentence: which word has the heaviest WEIGHT, what is its VALUE, so where does 3.4 land and why?
2. **DataLoader coverage never asked.** The roadmap lists Datasets/DataLoaders under PyTorch Fundamentals; check before Project 3 needs batching.
3. LSTM loose ends dropped by agreement; revisit only if they show up in transformer code.
4. **Next new idea:** where do the weights come from? (similarity scores, softmax, then query/key/value, one idea at a time). Ask first what you already know about dot products and softmax.
5. Not yet taught: multi-head attention, positional encoding, encoder-decoder, modern improvements.
6. Copyright-free rule stays active; flag anything that should not appear on stream before it comes up.
