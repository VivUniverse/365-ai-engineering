# Day 177 — Cross-Attention Hand-Over and Formal Names (Stream Summary)

**Series:** AI Engineering for 365 Days
**Category:** Phase 3 → Transformer Architecture → Encoder-Decoder and Cross-Attention
**Result:** Steps 4b and 5 CLOSED. The whole encoder-decoder piece is now CLOSED.
**Resources:** every example was hand-invented (toy sentences, toy numbers). Nothing from the 2017 paper was shown.

---

## 1. Opening

- Motivating opener and stream-safety flag (`cls` before going live, because the terminal path shows the Windows account name). Trigger typed exactly, first try.
- Recap with numbers on screen (your Day 176 work):

| | Sentence | Role |
|---|---|---|
| READ | the big dog runs | read by the encoder; the answer lives here |
| WRITTEN | le gros chien court | written by the decoder, one word at a time |

- Decoder = the writer. It sees only the words already written.
- Match: QUERY [1, 5] dotted with the KEYs of the READ words gave RAW SCOREs **[4, 10, 16, 7]** for the, big, dog, runs. **dog wins with 16.**

---

## 2. Step 4b — the HAND-OVER (CLOSED)

**The problem:** a RAW SCORE of 16 only says "look at dog." The writer needs the CONTENT of dog, so the scores become WEIGHTs and the WEIGHTs pick out VALUEs (same chain as self-attention, but the VALUEs come from the READ sentence's lists).

**Table A: RAW SCORE → WEIGHT** (d_k = 2, divide by 1.4142)

| READ word | RAW SCORE | ÷ 1.4142 | e^ of that | ÷ SUM (≈ 83,271) = WEIGHT |
|---|---|---|---|---|
| the | 4 | 2.8284 | ≈ 16.9 | 0.0002 |
| big | 10 | 7.0711 | ≈ 1,177.4 | 0.0141 |
| dog | 16 | 11.3137 | ≈ 81,936 | **0.9840** |
| runs | 7 | 4.9497 | ≈ 141.1 | 0.0017 |

**Table B: WEIGHT × VALUE = CONTRIBUTION**

| READ word | WEIGHT | VALUE | CONTRIBUTION |
|---|---|---|---|
| the | 0.0002 | [2, 0] | [0.0004, 0] |
| big | 0.0141 | [0, 3] | [0, 0.0423] |
| dog | 0.9840 | [7, 3] | [6.8880, 2.9520] |
| runs | 0.0017 | [1, 1] | [0.0017, 0.0017] |

- First spot: 0.0004 + 0 + 6.8880 + 0.0017 = 6.8901
- Second spot: 0 + 0.0423 + 2.9520 + 0.0017 = 2.9960
- **NEW VALUE = [6.8901, 2.9960]**, the content the writer receives from the READ sentence.
- For chat: *"The match says where to look. The WEIGHTs turn that into a blend of the READ words' VALUEs, and the blend is what the writer gets."*

**Your questions and answers**

- *Why is the NEW VALUE almost dog's VALUE [7, 3]?* You said dog's WEIGHT is the highest (and asked whether "highest" or "largest" is the right word: both are fine, and you correctly said WEIGHT, not VALUE). Free note: "highest" alone is a thin reason.
- Counterexample (EXAMPLE ONLY, same VALUEs): WEIGHTs 0.2 / 0.2 / **0.4** / 0.2 gave NEW VALUE [3.4, 2.0]. Dog is still the highest WEIGHT, but the result is far from [7, 3].
- *What must be true of dog's WEIGHT for the NEW VALUE to be almost dog's VALUE?* Your answer: dog's WEIGHT must be really high, close to 1, so it dominates; if it is only higher than the others, the NEW VALUE is a blend. **Correct.** (Small note: a WEIGHT close to 1 is automatically the highest, so you don't need to say both.)

---

## 3. Step 5 — formal phrasing (CLOSED)

### Name 1: masked self-attention

- The decoder's already-written words look at each other (self-attention on the WRITTEN sentence), but the next word and everything after it must stay covered, otherwise the writer would copy the answer.
- Fixed table (the writing word is covered too):

| Writing word | Visible (already written) | Covered |
|---|---|---|
| 2: gros | le | **gros**, chien, court |
| 3: chien | le, gros | **chien**, court |
| 4: court | le, gros, chien | **court** |

- **Masked** = a mask is the cover laid over the words you may not see.
- For chat: *"Masked self-attention is self-attention where each word can only look at the words already written. The mask covers the rest."*
- Practice (EXAMPLE ONLY, `la grenouille verte saute`, writing word 2):
  - Attempt 1: said la and grenouille visible. The slip came from my table, which left the writing word out of both columns (my miss, owned and fixed). You also asked a fair question, "which strip?", and I defined it: one line of French words is one strip, and READ vs WRITTEN says which of the two sentences it is.
  - Attempt 2: **la visible; grenouille, verte, saute masked**, with the right reason (the decoder has not written them yet). **Correct.**
  - READ or WRITTEN? You said WRITTEN (correct) with the reason "we are able to see it now." Free note: both sentences are on screen, so that is not the test. The real test: **a line with masked words has to be the WRITTEN sentence**, because only the writer works with a covered strip.

### Name 2: cross-attention in formal words

| Part of your dog example | Plain words | Formal phrasing |
|---|---|---|
| QUERY [1, 5] | what the writer ASKS | the **QUERY comes from the decoder** |
| KEYs the [4,0], big [0,2], dog [1,3], runs [2,1] | what the READ words are MATCHED on | the **KEYs come from the encoder output** |
| VALUEs the [2,0], big [0,3], dog [7,3], runs [1,1] | what the READ words HAND OVER | the **VALUEs come from the encoder output** |
| RAW SCOREs [4, 10, 16, 7], dog wins | the match | the **attention scores** |
| WEIGHTs → NEW VALUE [6.8901, 2.9960] | the blend the writer receives | the **cross-attention output** |

- New word: **encoder output** = the lists the encoder produced for the READ words, one list per word.
- For chat: *"In cross-attention, the QUERY comes from the decoder, and the KEYs and VALUEs come from the encoder output."*
- Your first answer flipped the sides (QUERY from the encoder, KEYs and VALUEs from the decoder). You got encoder = READ and decoder = WRITTEN right, and you saw that the two come from different sentences (that is the "CROSS").
- Trace-it fix, one half at a time using our own lines:
  - "Who ASKS?" → **the decoder asks, on the WRITTEN sentence.** (Wording note: the decoder works on the WRITTEN sentence; the sentence does not do the work.)
  - "Which sentence do the KEYs and VALUEs come from?" → **the READ sentence, on the encoder's side.** (Wording note: they come from the **encoder output**, not "the encoder" itself.)

### The three attentions side by side

| Name | QUERY from | KEYs and VALUEs from | Covered words? |
|---|---|---|---|
| **Self-attention** (encoder) | READ words | READ words | no |
| **Masked self-attention** (decoder) | WRITTEN words | WRITTEN words | yes |
| **Cross-attention** (decoder) | WRITTEN words (decoder) | READ words (encoder output) | no |

- For chat: *"The encoder reads with self-attention. The decoder writes with masked self-attention, then looks back at the encoder output with cross-attention."*

---

## 4. Encoder-Decoder piece — final state

| Step | Status |
|---|---|
| 1. The problem (two sentences, the answer lives in READ) | CLOSED Day 175 |
| 2. Encoder = the reader | CLOSED Day 175 |
| 3. Decoder = the writer | CLOSED Day 176 |
| 4a. Cross-attention match (dot product) | CLOSED Day 176 |
| 4b. Hand-over (WEIGHT, VALUE, NEW VALUE) | **CLOSED Day 177** |
| 5. Formal phrasing (masked self-attention, cross-attention) | **CLOSED Day 177** |

**Remaining before Project 3: 2 pieces**
1. ~~Encoder-decoder and cross-attention~~ DONE
2. Modern improvements (Flash Attention, KV caching, MoE): NEXT
3. Dataset gap-fill

---

## 5. Gaps to re-check (free notes, not blockers)

- Flipped sides (QUERY vs KEYs/VALUEs) on the first try. Fixed by tracing. One light cold check on a new example is worth doing.
- Label wording: "the written does that work" (the decoder works on WRITTEN), and "encoder" vs "encoder output."
- Right label, thin reason on "highest WEIGHT" and on "we are able to see it now" (both reasons were upgraded with a plain test).
- Visible vs covered: the writing word itself is covered (Day 176 flip, Day 177 table fix).

---

## 6. Where the stream ended

- Switched category to Modern Improvements (piece 2 of 3). Asked whether you have met Flash Attention, KV caching, or MoE. You were tired and stopped before reading it, so it is **re-posted fresh on Day 178**.
- KEYs and VALUEs from today are the stars of KV caching.
- No code written or run today. No new files in the project folder.
- Stopped tired. Honored immediately.

**Next stream: Day 178.**
