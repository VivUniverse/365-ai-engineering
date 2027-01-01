# Day 155: Softmax Divide Step CLOSED + Query/Key Introduced (Stream Summary)

**Series:** AI Engineering for 365 Days
**Category path:** Phase 3 -> The Transformer Architecture -> Self-Attention
**Where we ended:** Self-Attention step 1 (dot product) CLOSED on Day 154. Softmax divide step CLOSED today. Step 2 (Query / Key / Value) OPENED, with QUERY and KEY introduced.
**Stream end:** honest stop (tired). Not a skip, not a gap.

---

## 1. Stream-safety check
- Flagged at the start: the terminal prompt and tracebacks show your Windows user-folder path (OneDrive Desktop location). Your call whether it is public.
- No credentials, tokens, or `.env` content came up today.

## 2. Quick recap (opening)
- `dim` picks which numbers form a GROUP (dim=0 = a COLUMN, dim=1 = a ROW).
- Dot product = multiply MATCHING SPOTS, then add up. The result is the RAW SCORE.
- Bank RAW SCOREs: river 6, sat 4, watched 2.
- Bank WEIGHTs: 0.8668, 0.1173, 0.0159.
- NEW VALUE: 1.5327.

## 3. The softmax divide step (CLOSED)

### The full chain with the bank numbers
| Stage | river | sat | watched |
|---|---|---|---|
| RAW SCORE (dot product) | 6 | 4 | 2 |
| e^ number (e raised to the power of the RAW SCORE) | 403.43 | 54.6 | 7.389 |
| Divide each by the SUM of the e^ numbers (465.419) | | | |
| WEIGHT | 0.8668 | 0.1173 | 0.0159 |
| VALUE (the 1.0 / 5.0 / 5.0 column) | 1.0 | 5.0 | 5.0 |
| CONTRIBUTION (WEIGHT x VALUE) | 0.8668 | 0.5866 | 0.0794 |
| NEW VALUE (sum of CONTRIBUTIONs) | about 1.5327 | | |

Softmax STARTS at the RAW SCORE and ENDS at the WEIGHT.

### What you worked out today
1. **Calculator check:** 403.43 + 54.6 + 7.389 = **465.419** (top line verified). This matches the 465.42 in the table after rounding. (Using the unrounded e^ numbers the total is about 465.416; the WEIGHTs agree to 4 decimal places either way.)
2. **The divisor is the SUM of the e^ numbers, NOT the count of numbers.** You proved this yourself on Day 154 when dividing by 3 gave a total of 155.1396..., nowhere near 1.
3. **Order matters in division.** Your screenshot 465.419 / 54.6 = 8.52 had the order flipped. The correct line is **54.6 / 465.419 = 0.11731364...**, which is sat's WEIGHT. You fixed that order yourself.
4. **Sanity rule that fell out of it:** a WEIGHT is a share of a whole, so it must be between 0 and 1, and all the WEIGHTs together add to exactly 1. When a number fits no label (like 8.52), something upstream is off.
5. **Why dividing by the total works:** every number is divided by the SAME total, never by itself. Example only: 4, 6, 10 have total 20; 4/20 = 0.2, 6/20 = 0.3, 10/20 = 0.5; together they make 1. You mapped it correctly: **465.419 plays the role of the 20.**
6. **Check:** 0.8668 + 0.1173 + 0.0159 = 1 (done on the calculator).

### Fixes along the way
- "e raised to the power of the RAW SCORE" is now right (Day 154 had base and exponent flipped).
- Label fix: the number going into e^ is the RAW SCORE (not "raw data" or "raw values").
- Label fix: say **WEIGHT**, not "weight value." VALUE is reserved for the 1.0 / 5.0 / 5.0 column.
- Wording note: say "e^ numbers" and "the total (the sum)" for the divisor. "Values" and "total number" are slips worth cleaning up, but the logic was right.
- You asked "what are we working with right now?" Good question. Answer: Self-Attention, softmax divide step, then Query/Key/Value, then multi-head.

### Pace note
You pushed back that the divide step was taking too long and that you already knew it. That was fair, and the step was closed right then. Going forward: once your answer shows the logic, we move on, and label slips become one-line notes instead of extra questions.

## 4. NEW: Query / Key / Value (step 2, started)

### The problem it solves
In "the river bank," the word "bank" has to look around and decide which words matter to it. A word is doing two different jobs:
- **Asking:** "bank" wants to find out what is around it.
- **Being matched:** "river" has to wear something that other words can be compared against.

If one list did both jobs, "bank" would build its question from its own description and match itself best. So every word gets **two separate lists**:
- **QUERY** = the list a word uses to ASK.
- **KEY** = the list a word wears so others can MATCH against it.

### Your own numbers, relabeled (from Dot_Product_Practice.py)
| What you typed | Role |
|---|---|
| bank [2,1,1] | bank's QUERY |
| river [1,2,2] | river's KEY |
| sat [1,1,1] | sat's KEY |
| watched [0,1,1] | watched's KEY |

Bank's QUERY dotted with each KEY gave the RAW SCOREs 6, 4, 2. Those were the RAW SCOREs all along; I just had not told you which list was which.

### Still ahead in this step
- **VALUE** is the third piece: what a word hands over once it has been matched (the 1.0 / 5.0 / 5.0 column you already know).
- Where the QUERY/KEY/VALUE lists actually come from (they are produced by learned matrices, which ARE stored parameters the optimizer nudges; the attention WEIGHT is still just the computed result).

### Question left open (honest stop, answer next stream)
In bank [2,1,1] . river [1,2,2] = 6: which list is the QUERY, which is the KEY, and in one sentence, what does the 6 tell us about bank and river?

## 5. Hands-on today
No code files typed or run today. Work was conceptual plus Windows Calculator screenshots (top lines checked).

## 6. Rules honored
- **Copyright-free:** everything used today was hand-invented (bank/river/sat/watched toy numbers, the 4/6/10 example, calculator arithmetic). Nothing from the paper or any outside source.
- **Terminal commands:** none run.

## 7. Progress count
- Self-Attention: step 1 (dot product) CLOSED, divide step CLOSED, step 2 (Query/Key/Value) IN PROGRESS, step 3 (multi-head) still ahead.
- After Self-Attention + multi-head: 4 more Transformer subcategories (paper reading off-stream, positional encoding, encoder-decoder, modern improvements: Flash Attention, KV caching, MoE).
- Then Dataset class gap-fill and Project 3 (basic transformer from scratch in PyTorch).

## 8. Next stream (Day 156) plan
1. Trigger phrase, stream-safety flag, quick recap.
2. Re-pose the open Query/Key question above (one line).
3. VALUE as the third piece, then where the lists come from.
4. One quick ROW/COLUMN check (not done today).
5. Optional: one-try own-words restatement of the full chain (start and end of softmax).
6. torch.stack (you have never worked with it), then multi-head.
