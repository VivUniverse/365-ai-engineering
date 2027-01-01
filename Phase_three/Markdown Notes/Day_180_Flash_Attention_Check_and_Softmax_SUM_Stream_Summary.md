# Day 180: Flash Attention Own-Words Check and the Softmax SUM (Stream Summary)

**Series:** AI Engineering for 365 Days | **Day 180 of 365 (the halfway mark)**
**Where we are:** Phase 3 → Transformer Architecture → Modern Improvements → recap and tightening of Flash Attention (CLOSED Day 179). Step 3 of 3 (Mixture of Experts) was NOT started.

All examples below are hand-invented toy numbers and calculator arithmetic. Nothing from any paper, dataset or outside source was used.

---

## 1. Opening

- Exact trigger phrase on the first try.
- Stream-safety flag: the terminal prompt and tracebacks show the Windows user-folder path (his call whether that is public). Suggested clearing the screen before going live and cropping pasted output. No credentials in play.
- Count at the open: 3 steps left (feed-forward layer, MoE, residual connection + layer norm), then the Dataset gap-fill, then Project 3.

## 2. Recap with numbers

| Topic | Numbers |
|---|---|
| KV cache (the saved list), 5 words written | no cache: 5 KEYs recomputed. With cache: 1 |
| KV cache, 7 steps | no cache: 1+2+3+4+5+6+7 = 28 KEYs. With cache: 7 |
| 3 words, whole table | RAW SCOREs (match numbers) [10,4,8], [14,8,10], [3,0,3] = 9 on the desk |
| 3 words, one row at a time | 3 on the desk, 9 computed in total |
| 25 words | whole table: 625 on the desk. One row at a time: 25 on the desk. Computed in total: 625 both ways |

## 3. Flash Attention formal phrasing (posted fresh, mapped onto his 25-word numbers)

> "Flash Attention computes exact attention in blocks, so the full n x n attention matrix is never materialized in GPU memory."

| Formal words | Plain meaning |
|---|---|
| exact attention | the answers (NEW VALUEs) come out exactly the same as the normal way, not an approximation |
| in blocks | one small piece at a time (here: one row of 25 RAW SCOREs) |
| n x n attention matrix | the words x words table, 25 x 25 = 625 RAW SCOREs |
| materialized | all sitting there at once |
| GPU memory | the desk |

**For chat:** "Flash Attention computes attention in small pieces, so the full words x words table never sits on the desk, and the answers come out exactly the same."

## 4. Own-words check, part 1

**Question:** why can the one-row method get away with only 25 numbers on the desk at once, and why does the total still stay at 625?

**His answer:** "Because it does not compute the whole thing at once, rather it computes in blocks and saved the keys."

**Result:** half right. "Computes in blocks" is correct. "Saved the keys" is a mix-up with KV caching, a different trick. Side-by-side table used:

| | KV cache (saved list) | Flash Attention |
|---|---|---|
| Problem | the same KEYs recomputed every step: 28 vs 7 | the full 25 x 25 = 625 table sits on the desk at once |
| Trick | SAVE the KEYs and VALUEs and reuse them | finish one row, THROW AWAY its RAW SCOREs, move on |
| What shrinks | KEYs computed | RAW SCOREs on the desk at once: 625 → 25 |

The "why the total stays 625" half was parked.

## 5. Own-words check, part 2: does row 2 need row 1?

**His answer:** row 2 needs row 1's weight "to keep nudging it until it does match or be close to the target value."

**Result:** that is the training loop (loss, backward pass, optimizer step) from the MLP and RNN arcs. Inside one attention calculation there is no target and no nudging: it is a straight chain of arithmetic, run once.

## 6. Side question from him: "what are we SUMing?"

He asked: if we sum the e^ numbers we would only have one value, so how can we use softmax on it?

**His logic was RIGHT.** The SUM is ONE helper number (the divisor). Softmax is the whole chain, not a step after the SUM. Row 1:

| Step | Numbers | How many |
|---|---|---|
| RAW SCOREs | 10, 4, 8 | 3 |
| e^ of each | 22,026.47, 54.60, 2,980.96 | 3 |
| SUM | 22,026.47 + 54.60 + 2,980.96 = 25,062.03 | **1** |
| Divide EACH e^ by the SUM | 0.8789, 0.0022, 0.1189 | 3 |

WEIGHTs (shares that add to 1): 0.8789 + 0.0022 + 0.1189 = 1.0000.

**For chat:** "Softmax = e^ each number, add them all up for the SUM, divide each e^ by the SUM."

## 7. He computed row 2 himself (RAW SCOREs [14, 8, 10])

| Step | His result | Correct, rounded |
|---|---|---|
| e^14 | 1,202,604.28 | 1,202,604.28 |
| e^8 | 2,980.95 | 2,980.96 |
| e^10 | 22,026.46 | 22,026.47 |
| SUM | 1,227,611.69 | 1,227,611.71 |
| WEIGHTs | [0.9796, 0.0024, 0.0179] | same (right) |

Free note: ROUND, never chop. Method and WEIGHTs were fully right. He also noticed that e^10 and e^8 appear in both rows. That was a fair catch and the table's fault: row 2's RAW SCOREs 10 and 8 happen to equal numbers in row 1, so a repeated number proves nothing about reuse. What matters is where each number COMES FROM.

## 8. Where a RAW SCORE comes from (posted; he did NOT read it)

A RAW SCORE = a QUERY (what a word asks) times a KEY (the label a word shows). The three KEYs are shared by every row: [3,1], [2,0], [2,1].

| | vs KEY 1 [3,1] | vs KEY 2 [2,0] | vs KEY 3 [2,1] |
|---|---|---|---|
| Row 1, QUERY [2,4] | 2×3 + 4×1 = **10** | 2×2 + 4×0 = **4** | 2×2 + 4×1 = **8** |
| Row 2, QUERY [4,2] | 4×3 + 2×1 = **14** | 4×2 + 2×0 = **8** | 4×2 + 2×1 = **10** |

Row 2 uses only its OWN QUERY and the shared KEYs. Row 1's RAW SCOREs never enter the multiplication. **Reusable test:** erase row 1 completely. Does row 2 still get the same answer? If yes, row 2 never needed row 1.

The final question of the stream (does row 2 still get [14, 8, 10] after row 1's RAW SCOREs are thrown away, and why?) was **NOT answered**.

## 9. How the stream ended

He said he has not worked with "them" and needs them taught from scratch (which part he meant was not named), did not read the last message, and was tired. Stop honored immediately, no question. Two separate files requested: this summary and the Day 181 transfer prompt.

## 10. Still open (carried to Day 181)

- Flash Attention own-words check: why throwing row 1's RAW SCOREs away is SAFE (row 2 never uses them), and why the total stays 625.
- Which "them" needs teaching from scratch (ask one line at the open).
- The unread RAW SCORE table message (re-post fresh).
- MoE, feed-forward layer, residual connection + layer norm: not yet taught. Zero-assumption already answered (all three from scratch).

## 11. Words and ideas to keep practicing

- KV caching (SAVES and reuses) vs Flash Attention (THROWS AWAY, in pieces): two different tricks.
- No target or nudging inside one attention calculation; that belongs to the training loop.
- SUM = the single divisor inside softmax; softmax = e^, SUM, divide.
- Round, never chop.
