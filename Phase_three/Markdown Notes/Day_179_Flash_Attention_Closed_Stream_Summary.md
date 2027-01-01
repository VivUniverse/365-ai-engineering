# Day 179 — Flash Attention CLOSED, Mixture of Experts (MoE) Opened

**Series:** AI Engineering for 365 Days
**Where this sits:** Phase 3 → Transformer Architecture → Modern Improvements
**Status at the end of the stream:** Step 1 (KV caching) CLOSED on Day 178. Step 2 (Flash Attention) CLOSED today. Step 3 (MoE) opened: zero-assumption answered, teaching not started.

---

## 1. Recap with real numbers (re-exposure)

**KV cache (the saved list of KEYs and VALUEs)**

| | Without the cache | With the cache |
|---|---|---|
| 5 words already written, one step | 5 KEYs computed | 1 KEY computed |
| 7 steps in total | 1+2+...+7 = **28** | **7** |

**The 3-word table.** Each RAW SCORE (the match number, QUERY · KEY) comes from one QUERY (what a word asks) and one KEY (the label a word shows).

| | KEY [3,1] | KEY [2,0] | KEY [2,1] |
|---|---|---|---|
| QUERY [2,4] | 10 | 4 | 8 |
| QUERY [4,2] | 14 | 8 | 10 |
| QUERY [0,3] | 3 | 0 | 3 |

3 rows × 3 columns = **9** RAW SCOREs.

**Row 1 carried to the end:** RAW SCOREs [10, 4, 8] → WEIGHTs (shares that add to 1) [0.8789, 0.0022, 0.1189] → multiply each by its VALUE (what a word hands over) [4,2], [6,4], [1,0] → NEW VALUE **[3.6475, 1.7665]**.

---

## 2. Flash Attention

### The one idea that made it click
Two different things can be counted:

- **On the desk** = how many RAW SCOREs sit in memory at the same moment.
- **Computed so far** = how many RAW SCOREs the computer has worked out in total.

The 3-word table, one row at a time:

| Moment | On the desk at once | Computed so far |
|---|---|---|
| Row 1 being computed: [10, 4, 8] | 3 | 3 |
| Row 1's NEW VALUE finished, scores thrown away | 0 | 3 |
| Row 2 being computed | 3 | 6 |
| Row 2's NEW VALUE finished, scores thrown away | 0 | 6 |
| Row 3 being computed | 3 | **9** |

**Why throwing row 1 away is allowed:** row 1's scores only exist to build row 1's NEW VALUE. Once that is finished, row 2 never needs them.

### Your answers today

| Question | Your answer | Result |
|---|---|---|
| 50 words, whole-table method, most in memory at once | 2,500 | RIGHT |
| 15 words, one-row method, most in memory at once | 225 | Not right. Correct: **15**. 225 is the whole-table number. |
| 15 words, total computed over all rows | You reasoned that the total keeps adding up, then hit your limit. Told: **225** | Your idea was right |
| 25 words, whole-table method, most in memory at once | 625 | RIGHT |
| 25 words, one-row method, most in memory at once | 25 | RIGHT |
| 25 words, total computed by each method | 625 and 625 (same) | RIGHT |

Free notes: the "I counted by..." lines were skipped (not chased). The 50-word second answer ("2500") had no label, so it was parked; the 25-word question covered it.

### Closed
- Same work either way: 25 rows × 25 columns = 625 RAW SCOREs computed by both methods.
- Whole table: all 625 sit in memory at once. One row at a time: only 25.
- The answers come out **exactly the same** (not an approximation). Only the memory held at one time shrinks.

### For chat
"Flash Attention computes attention in small pieces, so the full words × words table never sits in memory, and the answers come out exactly the same."

### Formal phrasing (posted at the end; you were tired and had not read it, so it comes back fresh on Day 180)
*"Flash Attention computes exact attention in blocks, so the full n × n attention matrix is never materialized in GPU memory."*

| Formal words | What it means in YOUR 25-word example |
|---|---|
| exact attention | the answers are exactly the same, not an approximation |
| in blocks | one small piece at a time (one row in the toy version; real Flash Attention uses small blocks of rows) |
| n × n attention matrix | the words × words table: 25 × 25 = 625 RAW SCOREs |
| materialized | all 625 held in memory at once, which never happens |
| GPU memory | the desk, where numbers sit while they are being used |

---

## 3. Mixture of Experts (MoE): opened, not yet taught

**Zero-assumption answer:** you have **not** met any of the three block pieces below and need all of them taught from scratch.

| Piece | One-line preview (not taught yet) |
|---|---|
| Feed-forward layer | a small MLP applied to each word's list of numbers on its own |
| Residual connection | a shortcut that adds a layer's input back onto its output |
| Layer norm | a step that rescales each word's list of numbers |

MoE builds on the feed-forward layer: instead of one feed-forward MLP that every word passes through, there are several small "expert" MLPs plus a router that picks which to use. So the feed-forward layer has to come first.

**Updated step count (a suggestion for Day 180; your answers decide):**
1. Feed-forward layer (needed before MoE)
2. MoE
3. Residual connection + layer norm (one short step)

That is **3 steps**, then the Dataset gap-fill, then Project 3.

---

## 4. Carry-forward checklist

- [ ] Re-post the Flash Attention formal-phrasing table fresh (not read today)
- [ ] One own-words cold check on Flash Attention (why total work stays the same but memory at once shrinks)
- [ ] Teach the feed-forward layer, then MoE, then residual + layer norm
- [ ] Day 148 corrections to re-check lightly once: "waits = less GPU" was WRONG (total work grows quadratically; the win is parallel time and it needs more GPU memory); "store as much as they want" was half right (each list is fixed length d_model, the NUMBER of lists is limited by GPU memory)
- [ ] Parked by your choice (offered once): Day 149 `probability[0,0]` trace/fix, Day 148 `loss_fn(scores, target)` in own words, Day 146 leftovers, `Self_attention_one.py` (never typed), Dataset class

## 5. Today's stream-safety note
Terminal prompt and tracebacks show your Windows user-folder path. Run `cls` before going live and crop pasted terminal output. No credentials appeared today.

**Next stream: Day 180.** Stream title: "<Phase 3 Topic> (Day 180/365) | AI Engineering for 365 Days [Horizontal Stream]".
