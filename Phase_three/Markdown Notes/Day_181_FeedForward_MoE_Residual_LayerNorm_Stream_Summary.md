# Day 181 — Modern Improvements Complete: Flash Attention Check, Feed-Forward Layer, MoE, Residual Connection, Layer Norm

**Series:** AI Engineering for 365 Days | **Category path:** Phase 3 → Transformer Architecture → Modern Improvements → Step 3 of 3

All numbers, tables and sentences below are hand-made toy examples (copyright-free). Nothing from the 2017 paper or any other source was shown.

---

## 1. Stream at a glance

| # | Piece | Status |
|---|---|---|
| 0 | Opening: trigger (exact, first try), stream-safety flag, recap A–D | done |
| 1 | Flash Attention own-words check (does row 2 need row 1?) | **CLOSED** |
| 2 | Feed-forward layer | **CLOSED** |
| 3 | Mixture of Experts (MoE) | **CLOSED** |
| 4 | Residual connection | **CLOSED** |
| 5 | Layer norm | **CLOSED at exposure level** (returns as code, Day 182) |

**Modern Improvements block is now COMPLETE:** KV caching (Day 178), Flash Attention (Day 179), then today's four pieces.
**Left before Project 3:** Dataset gap-fill.

---

## 2. Opening recap (real numbers, all things you already knew)

You confirmed you know all of A–D and explain them on stream as you read. The Day 180 "I have not worked with them" was a tired-stop mix-up, so nothing was rebuilt.

**A. RAW SCORE** (the match number) = QUERY · KEY

| | QUERY | KEY [3,1] | KEY [2,0] | KEY [2,1] |
|---|---|---|---|---|
| row 1 | [2,4] | 2×3 + 4×1 = **10** | 2×2 + 4×0 = **4** | 2×2 + 4×1 = **8** |
| row 2 | [4,2] | 4×3 + 2×1 = **14** | 4×2 + 2×0 = **8** | 4×2 + 2×1 = **10** |

**B. Softmax, row 1:** e^ of each RAW SCORE, ÷ ONE SUM (25,062.03) = WEIGHTs 0.8789 / 0.0022 / 0.1189.

**C. KV cache:** 5 words written → 5 KEYs without the cache vs 1 with it; 7 steps → 28 vs 7.

**D. Flash Attention, 25 words:** 625 RAW SCOREs computed either way; 625 on the desk at once (full table) vs 25 (one row at a time).

---

## 3. Flash Attention own-words check — CLOSED

**Question:** row 1 is finished and its RAW SCOREs [10, 4, 8] are thrown away. Row 2's QUERY is [4, 2]. Does row 2 still get [14, 8, 10], and why?

**Your answer:** no number from row 1 is related to row 2; multiplying row 2's QUERY by the KEYs gives [14, 8, 10]. ✅

**Free precision note:** row 1 and row 2 share the same KEYs, but those are *common inputs*, not row 1's *results*. Row 1's QUERY and RAW SCOREs never enter row 2.

**Why the total stays 625 (stated plainly, no question):** all 25 rows still make their own 25 RAW SCOREs (25 × 25). Flash Attention only erases each row after finishing it, so the desk never holds more than 25 at once.

**TEST to reuse:** erase row 1 completely. Does row 2 get the same answer? (Yes.)

---

## 4. Feed-forward layer — CLOSED

**The hole it fills:** attention lets words mix with each other. Nothing yet works on ONE word's own list by itself.

**EXAMPLE ONLY.** Both words use the same two weight tables:
- W_1 = [[1, −1, 2], [0, 1, 1]] (2 numbers in, 3 in the middle)
- W_2 = [[1, 0], [2, 1], [0, 1]] (3 in the middle, 2 out)

| | word 1, list [5, 2] | word 2, list [1, 4] |
|---|---|---|
| middle, 1st | 5×1 + 2×0 = **5** | 1×1 + 4×0 = **1** |
| middle, 2nd | 5×(−1) + 2×1 = **−3** | 1×(−1) + 4×1 = **3** |
| middle, 3rd | 5×2 + 2×1 = **12** | 1×2 + 4×1 = **6** |
| after ReLU | [5, **0**, 12] | [1, 3, 6] |
| out, 1st | 5×1 + 0×2 + 12×0 = **5** | 1×1 + 3×2 + 6×0 = **7** |
| out, 2nd | 5×0 + 0×1 + 12×1 = **12** | 1×0 + 3×1 + 6×1 = **9** |
| **list out** | **[5, 12]** | **[7, 9]** |

2 numbers in, 2 numbers out. Word 2's answer uses only word 2's list and the shared tables.

**Question:** the sentence has 50 words. Does the layer hold 1 W_1 table or 50?

**Your answer:** one; all it needs is the weights to multiply by the word's list, and it could be 1 word or 500, the logic stays the same. ✅

**Notes:**
- Label slip: say **weight table**, not "a weight's list". There are two shared tables, W_1 and W_2.
- Reusable TEST: word 1 and word 2 both multiplied by the exact same W_1 numbers. Adding a word adds a new **list**, never a new table.

**Earlier work reappearing (CNN kernel):** one kernel [2, 1] slides over [1, 3, 2]: 2×1 + 1×3 = **5**, then 2×3 + 1×2 = **8**. One set of weights, reused at every spot. The feed-forward layer reuses one set of tables at every word.

**For chat:** "After attention mixes the words, the feed-forward layer runs every word's list through the same small MLP, one word at a time, with no mixing."

**Formal phrasing, mapped:**

> "A position-wise feed-forward network applies the same two-layer MLP independently to each token's vector, so the output has the same shape as the input."

| formal phrase | on your table |
|---|---|
| position-wise / to each token | one word at a time, one row at a time |
| the same two-layer MLP | the same W_1, then ReLU, then W_2 for every word |
| independently | word 2's answer used only word 2's list |
| token's vector | one word's list, like [5, 2] |
| same shape as the input | 2 numbers in, 2 numbers out |

---

## 5. Mixture of Experts (MoE) — CLOSED

**The hole it fills:** to make the feed-forward layer smarter you make its tables bigger, and then every word pays for it.

| layer | numbers stored | numbers ONE word uses |
|---|---|---|
| the layer you built (W_1 2×3, W_2 3×2) | 6 + 6 = **12** | **12** |
| middle doubled (W_1 2×6, W_2 6×2) | 12 + 12 = **24** | **24** |

**The fix:** keep 3 small MLPs (each its own copy of the layer, 12 numbers each) plus a small picker table. EXAMPLE ONLY: R = [[2, 0, 1], [0, 3, 1]]

| | word A, list [4, 1] | word B, list [1, 6] |
|---|---|---|
| score for MLP 1 | 4×2 + 1×0 = **8** | 1×2 + 6×0 = **2** |
| score for MLP 2 | 4×0 + 1×3 = **3** | 1×0 + 6×3 = **18** |
| score for MLP 3 | 4×1 + 1×1 = **5** | 1×1 + 6×1 = **7** |
| highest score | MLP 1 | MLP 2 |

Word A goes ONLY to MLP 1; word B goes ONLY to MLP 2. The other MLPs do nothing for that word.

| layer | numbers stored | numbers ONE word uses |
|---|---|---|
| the layer you built | 12 | 12 |
| 3 small MLPs, word sent to one | 3 × 12 = **36** | **12** |

**Names:**
- **expert** = a small MLP that handles some of the words
- **router** = the picker that scores the experts and chooses
- **Mixture of Experts (MoE)** = the whole idea

**Question:** 6 experts, each stores 20 numbers, the router sends each word to ONE expert (ignore the router's own numbers). (a) Total stored? (b) Numbers ONE word uses?

**Your answer:** 120 stored, 20 used. ✅ BOTH RIGHT.

| | answer | how it's built |
|---|---|---|
| stored in total | **120** | 6 experts × 20 |
| used by ONE word | **20** | only the chosen expert's 20 do work |

**Notes:** you skipped the "how you counted" sentence (free note). Reusable TEST: **stored = all experts added up; used = only the expert the word was sent to.**
Real models often send each word to the **top 2** experts and mix their answers. We used 1 so the count stays clean.

**Earlier work reappearing:** the router's scores are LIST × MATRIX from the attention chain. Word A's list [4, 1] against the router's first column [2, 0] gives 4×2 + 1×0 = **8**, the same move as QUERY [2, 4] against a KEY: 2×3 + 4×1 = **10**.

**For chat:** "More experts means more stored numbers, but each word only visits a few, so the work per word stays the same."

**Formal phrasing, mapped:**

> "A Mixture-of-Experts layer replaces the single feed-forward network with many expert networks and a router that sends each token to only a few of them, so the parameter count grows while the compute per token stays roughly constant."

| formal phrase | on your tables |
|---|---|
| replaces the single feed-forward network | the one W_1/W_2 set is swapped for 3 sets (your 6 experts) |
| expert networks | the small MLPs |
| router | the picker table R |
| sends each token to only a few of them | word A went to MLP 1 only |
| parameter count grows | numbers stored: 12 → 36 (yours: 120) |
| compute per token stays roughly constant | numbers one word uses: still 12 (yours: 20) |

---

## 6. Residual connection — CLOSED

**The hole it fills:** a layer hands back its output and the input list is gone. If the layer wipes out its own work, the word is lost.

| | list going in | layer's output | what the next layer receives |
|---|---|---|---|
| a layer that works | [5, 2] | [5, 12] | [5, 12] |
| a bad layer (middle all negative, ReLU made them 0) | [5, 2] | [0, 0] | [0, 0], **the word is GONE** |

**The fix: add the input back onto the output.**

| | layer's output | + input [5, 2] | next layer receives |
|---|---|---|---|
| layer that works | [5, 12] | 5+5, 12+2 | **[10, 14]** |
| bad layer | [0, 0] | 0+5, 0+2 | **[5, 2]** |

**Name:** the **residual connection** = the shortcut that adds a layer's input back onto its output.

**Question:** [7, 3] goes in, the layer outputs [2, −4]. (a) What comes out of the residual connection? (b) Why is it a better thing to hand on than [2, −4] alone?

**Your answer:** (a) [9, −1] ✅ (7+2 = 9, 3+(−4) = −1). (b) the new list keeps the original and adds the layer's work on top. ✅ core right.

**Notes:**
- Word fix: [2, −4] is not *unrelated* to [7, 3] (the layer computed it *from* [7, 3]). The real danger is that the output **can lose** the original.
- Say **list**, not "number".
- You skipped typing each addition (free note).
- Reusable TEST: pretend the layer outputs [0, 0]. Without the shortcut the next layer gets [0, 0], and the word is gone. With it: [7, 3] + [0, 0] = **[7, 3]**.

**Earlier work reappearing (vanishing gradients and the LSTM cell state).** EXAMPLE ONLY: each layer passes back 0.1 of the signal through its own work.

| | passed back through 3 layers |
|---|---|
| no shortcut | 0.1 × 0.1 × 0.1 = **0.001** |
| with the shortcut (each layer passes 1 + 0.1) | 1.1 × 1.1 × 1.1 = **1.331** |

Same job as the LSTM cell state: carry the old value forward by adding.

**For chat:** "A residual connection adds the input back onto the output, so a layer can only adjust a word, never erase it."

**Formal phrasing, mapped:**

> "A residual connection computes x + F(x), so the layer only has to learn a correction to its input, and gradients have a direct path backward."

| formal phrase | on your numbers |
|---|---|
| x | the list going in: [7, 3] |
| F(x) | the layer's output: [2, −4] |
| x + F(x) | your answer: [9, −1] |
| learns a correction to its input | [2, −4] is the *change* applied to [7, 3] |
| direct path backward | the 1.331 row above |

---

## 7. Layer norm — CLOSED at exposure level

**The hole it fills:** each residual add piles more numbers onto a word's list, so the same word can end up at very different sizes. EXAMPLE ONLY:

| | word 1 | word 2 |
|---|---|---|
| list | [5, 11, 11, 13] | [50, 110, 110, 130] |

Word 2 is the same pattern as word 1, just 10× bigger. Bigger numbers hurt softmax (e^10 = 22,026.47 vs e^14 = 1,202,604.28).

**Plain labels:** **mean** = the average of the numbers in the list. **spread** = how far the numbers sit from that average, in one typical number.

**The 4 steps:**

| step | word 1 [5, 11, 11, 13] | word 2 [50, 110, 110, 130] |
|---|---|---|
| 1. find the mean | 40 ÷ 4 = **10** | 400 ÷ 4 = **100** |
| 2. subtract the mean from each | **[−5, 1, 1, 3]** | **[−50, 10, 10, 30]** |
| 3. spread: square each, average, square root | 25+1+1+9 = 36; 36 ÷ 4 = 9; √9 = **3** | 3,600; ÷ 4 = 900; √900 = **30** |
| 4. divide each step-2 number by the spread | **[−1.6667, 0.3333, 0.3333, 1]** | **[−1.6667, 0.3333, 0.3333, 1]** |

Both words come out as the **exact same list**. The size difference is gone, the pattern is kept. Each word used only its own list, with no mixing between words.

**Name:** **layer norm** = recentering and rescaling ONE word's list so its numbers center on 0 with spread 1.

**Question:** list [1, 3, 3, 5]. (a) Run the 4 steps, round to 4 decimals. (b) Will [10, 30, 30, 50] give the same final list, and why?

**Your run vs the correct run:**

| step | your run | correct run |
|---|---|---|
| 1. mean | 3.75 | 1+3+3+5 = 12; 12 ÷ 4 = **3** |
| 2. subtract the mean | [−2.75, −0.75, −0.75, 1.25] | [−2, 0, 0, 2] |
| 3. spread | 10.25, then √ = 3.201 | 4+0+0+4 = 8; **8 ÷ 4 = 2**; √2 = **1.4142** |
| 4. divide | [−0.85, −0.23, −0.23, 0.39] | **[−1.4142, 0, 0, 1.4142]** |

**The two slips (the method was nearly all there):**
- **Slip 1, arithmetic:** the numbers add to 12, not 15. Your subtraction method was right for your mean.
- **Slip 2, skipped step:** spread = square root of the **average** of the squares. You added the squares and took the square root without the ÷ 4. Your squares (7.5625, 0.5625, 0.5625, 1.5625) and your 10.25 were right for your numbers.
- **Free notes:** √10.25 = 3.2016, so 3.201 was chopped, and −0.859 rounds to −0.86. Round, never chop. You gave 2 decimals; I asked for 4.

**Reusable TEST:** after step 2 the list must add to **0**. Yours was −2.75 − 0.75 − 0.75 + 1.25 = −3, which would have caught the mean slip. The correct run: −2 + 0 + 0 + 2 = **0** ✓.

**(b), answered plainly:** the final list is the **same**. [10, 30, 30, 50] is [1, 3, 3, 5] × 10. Mean 30, subtract → [−20, 0, 0, 20], squares 400+0+0+400 = 800, ÷ 4 = 200, √200 = 14.1421, final [−1.4142, 0, 0, 1.4142].

**Tired stop honored:** you said you understand the logic, so layer norm is closed at exposure level. It comes back as **code** next stream (the model does the arithmetic), plus one own-words check on the ÷ 4.

**For chat:** "Layer norm takes one word's list, subtracts its average, and divides by its spread, so every word's list comes out at the same size."

**Formal phrasing, mapped:**

> "Layer normalization subtracts the mean and divides by the standard deviation of each token's vector, so every token has zero mean and unit variance."

| formal phrase | on your numbers |
|---|---|
| mean | the 3 |
| standard deviation | the spread, 1.4142 |
| each token's vector | one word's list, [1, 3, 3, 5] |
| zero mean, unit variance | the final list adds to 0, with spread 1 |

---

## 8. One-glance cheat table (plain label → formal name)

| plain label | formal name |
|---|---|
| per-word processor, same tables for every word | feed-forward layer (position-wise FFN) |
| small MLP | expert |
| the picker | router |
| many experts, each word visits only a few | Mixture of Experts (MoE) |
| add the input back onto the output | residual connection, x + F(x) |
| recenter and rescale one word's list | layer norm |
| the desk | GPU memory |

---

## 9. Things to remember (patterns from today)

- Right logic on the first try for: sharing one set of tables, the stored-vs-used count, adding the input back.
- Slips to watch: **arithmetic when tired** (mean 15 vs 12), **skipping the divide in a multi-step formula**, **chopping instead of rounding**, **labels** ("weight's list", "number" for list, "not related" for "can lose").
- Habit worth keeping: you ask "did I phrase that correctly?" and that is the right instinct. Keep doing it.
- Late in the stream, hand-computing four steps plus a reasoning part was too heavy. Layer norm goes to code next time.

---

## 10. Files and next steps

- **New code file today:** none.
- **Count of Modern Improvements:** complete. Left before Project 3: **Dataset gap-fill** (first ask whether you know `__len__` and `__getitem__`).
- **Day 182 plan:** motivating opener, trigger, stream-safety flag, recap with numbers on screen (feed-forward [5,2] → [5,12]; MoE 120 vs 20; residual [9,−1]; layer norm [1,3,3,5] → [−1.4142, 0, 0, 1.4142]); layer norm as **code** and the own-words ÷ 4 check; then the Dataset gap-fill; then Project 3.
- **Stream-safety reminder:** clear the terminal (`cls`) before going live, and crop the Windows user-folder path out of pasted terminal output unless you've decided it's public.
