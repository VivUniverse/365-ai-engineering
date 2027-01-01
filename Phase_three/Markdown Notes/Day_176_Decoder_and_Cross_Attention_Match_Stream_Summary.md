# Day 176: The Decoder (Writer) and the Cross-Attention Match: Stream Summary

**Series:** AI Engineering for 365 Days
**Category:** Phase 3 → Transformer Architecture → Encoder-Decoder and Cross-Attention

## Where the 5 steps stand

| Step | Topic | Status |
|---|---|---|
| 1 | The problem (two sentences: READ and WRITTEN) | CLOSED Day 175 |
| 2 | The reader = ENCODER | CLOSED Day 175 |
| 3 | The writer = DECODER | **CLOSED today** |
| 4a | The look-back, part 1: the MATCH (cross-attention) | **CLOSED today** |
| 4b | The look-back, part 2: the HAND-OVER (WEIGHT, VALUE, NEW VALUE) | OPEN (next stream) |
| 5 | Formal phrasing (including the formal name for the covered strip) | OPEN |

**Steps left in this piece: 2** (4b and 5). After that: modern improvements (Flash Attention, KV caching, MoE), Dataset gap-fill, then Project 3.

---

## 1. Opening recap (Day 175 work, with numbers)

Toy pair (Spanish, used Day 175): READ `the black cat sleeps`, WRITTEN `el gato negro duerme`.

| Already written | Next word | Where the answer lives |
|---|---|---|
| nothing | el | READ sentence: "the" |
| el | gato | READ sentence: "cat" |
| el gato | negro | READ sentence: "black" |
| el gato negro | duerme | READ sentence: "sleeps" |

The ENCODER read 4 READ words (d_model = 8): [4, 8] in, then embeddings + position list added, then self-attention, then [4, 8] out. Each output list knows EVERY word. The encoder writes NOTHING.

## 2. Side questions from your chat

**How do you say READ?** "Reed", as in "I am reading this book". It is the sentence the encoder is reading right now. WRITTEN is the sentence being written. (Say the word and we can rename the labels if it keeps tripping you.)

**Why Spanish? Why translate at all?**

| Reason | What it shows us |
|---|---|
| Two different sentences exist | One is READ, one is WRITTEN, so the encoder and decoder each get a clear job |
| The answer is in the READ sentence | The writer has to look back at it (step 4) |
| Roadmap, Project 3 | "translate simple sentences or generate short text": either path is open |

Spanish had no special reason. **You chose French** from now on (Japanese was mentioned; it breaks the word-for-word counting, so it stays a possible bonus for later).

French pairs (all hand-invented):

| READ | WRITTEN |
|---|---|
| the black cat sleeps | le chat noir dort |
| the green frog jumps | la grenouille verte saute |
| the big dog runs | le gros chien court |

## 3. Step 3: the decoder (CLOSED)

**The hole:** the encoder only outputs lists of numbers. Something still has to WRITE the sentence.

The WRITTEN sentence on a strip, with every word not yet written covered (Spanish example `el coche rojo para`):

| Writing word # | Visible on the strip | Covered |
|---|---|---|
| 1 | nothing | el coche rojo para |
| 2 | el | coche rojo para |
| 3 | el coche | rojo para |
| 4 | el coche rojo | para |

**DECODER = the writer.** It writes the WRITTEN sentence ONE word at a time and sees only the words ALREADY WRITTEN.

**For chat:** the decoder is the writer. It writes the answer sentence one word at a time and sees only the words already written.

**Your answers:**
- First try on `la grenouille verte saute`, writing word 3: you said "la" and "grenouille" are covered. That was FLIPPED.
- After one trace-it nudge (look at which column the already-written words sat in) you fixed it yourself: "la" and "grenouille" are already written, "verte" is not there yet. Logic RIGHT. Free notes: "saute" is also not there yet, and "stored" is not the word (they are simply already written).
- You said "la" is in the read sentence. It is not: the covered strip is ALWAYS the WRITTEN sentence.

| Name | Sentence | Words | Who handles it |
|---|---|---|---|
| READ | the green frog jumps | the, green, frog, jumps | encoder |
| WRITTEN | la grenouille verte saute | la, grenouille, verte, saute | decoder |

## 4. Step 4a: the look-back, the MATCH (CLOSED)

**The hole:** the writer holds only `la grenouille`. The answer lives in the encoder's lists of the READ sentence.

**Your answers:**
- The answer lives in the READ sentence (you named it yourself, so the Day 175 slip is fixed).
- For the word `verte` you first said "frog / verte". Your reason: matching WORD POSITIONS (0, 1, 2, 3).
- Testing that rule on `the black cat sleeps` / `le chat noir dort` showed it breaks: `chat` is word 2 but `cat` is word 3, and `noir` is word 3 but `black` is word 2. The rule works in rows 1 and 4 only by luck. What holds in every row is MATCHING, not counting.
- You then pointed out that you do not know these languages and expected the model to do the matching by itself. **You were right on both counts.** That question was unfair, and the model does do the matching itself, with numbers.
- Answer for `verte`: the READ word is **green**.

**How the model matches (EXAMPLE numbers only):** the writer has written `la grenouille`. Its QUERY (what it ASKS) is [3, 2]. Each READ word has a KEY (what gets MATCHED). RAW SCORE = dot product.

| READ word | KEY | RAW SCORE |
|---|---|---|
| the | [1, 0] | 3×1 + 2×0 = 3 |
| green | [2, 3] | 3×2 + 2×3 = 6 + 6 = **12** |
| frog | [0, 1] | 3×0 + 2×1 = 2 |
| jumps | [1, 1] | 3×1 + 2×1 = 5 |

The biggest RAW SCORE is the match. No French is used anywhere. Training nudges the matrix numbers until the right READ word gets the biggest score.

**CROSS-ATTENTION:** in self-attention the QUERY and KEYs come from the SAME sentence. Here the QUERY comes from the writer and the KEYs come from the encoder's READ lists, so the attention CROSSES from one sentence to the other.

**For chat:** cross-attention is the writer asking a QUERY, the READ words' KEYs answering, and the biggest RAW SCORE being the match. It is the same dot product, just across two sentences.

**Your practice question (new pair):** READ `the big dog runs`, the writer has written `le gros`. QUERY [1, 5].

| READ word | KEY | Your typed math | Verdict |
|---|---|---|---|
| the | [4, 0] | 1×4 = 4, 5×0 = 0, "1 + 0 = 1" | products right; sum slip (4 + 0 = 4) |
| big | [0, 2] | 1×0 = 0, 5×2 = 10, 0 + 10 = 10 | right |
| dog | [1, 3] | 1×1 = 1, 5×3 = 15, 1 + 15 = 16 | right |
| runs | [2, 1] | 1×2 = 2, 5×1 = 5, 2 + 5 = 7 | right |

Correct RAW SCOREs: [4, 10, 16, 7]. The winner is **dog** (16). You did not type the winner (free note). Every multiplication was typed, which is the habit to keep.

## 5. Posted at the end, NOT yet read: the hand-over (step 4b)

A RAW SCORE is just a number. The writer needs CONTENT from the READ sentence: the VALUE (what a READ word HANDS OVER), taken from the same encoder lists. This is the same WEIGHT × VALUE → NEW VALUE chain as self-attention.

Scores [4, 10, 16, 7] → divide by 1.4142 (d_k = 2) → e^ → divide by the sum → WEIGHTs. VALUEs are invented, EXAMPLE only:

| READ word | WEIGHT | VALUE | CONTRIBUTION (WEIGHT × VALUE) |
|---|---|---|---|
| the | 0.0002 | [2, 0] | [0.0004, 0] |
| big | 0.0141 | [0, 3] | [0, 0.0423] |
| dog | 0.9840 | [7, 3] | [6.8880, 2.9520] |
| runs | 0.0017 | [1, 1] | [0.0017, 0.0017] |

NEW VALUE = sum of the CONTRIBUTIONs: x = 0.0004 + 0 + 6.8880 + 0.0017 = 6.8901, y = 0 + 0.0423 + 2.9520 + 0.0017 = 2.9960. So the writer receives **[6.8901, 2.9960]**.

**Open question (unanswered, to start next stream):** that NEW VALUE came out almost exactly equal to dog's VALUE [7, 3]. Why so close? One short sentence.

## 6. Words and labels so far

| Word | Meaning |
|---|---|
| READ | the sentence the encoder reads (say "reed") |
| WRITTEN | the sentence the decoder writes |
| ENCODER | the reader: embeddings, position list added, self-attention; [n, d_model] in = out |
| DECODER | the writer: one word at a time, sees only the words already written |
| QUERY / KEY | what the writer ASKS / what a READ word offers to be MATCHED |
| RAW SCORE | dot product of QUERY and KEY |
| CROSS-ATTENTION | QUERY from the writer, KEYs (and VALUEs) from the READ lists |
| WEIGHT, VALUE, NEW VALUE | shown today, still to be closed in step 4b |

## 7. Slips to watch (free notes, not gaps in understanding)

1. Flipped visible and covered words (fixed by one trace-it nudge).
2. Naming the sentence: "la" is in the WRITTEN sentence, not READ (second time this has come up).
3. Building a rule from surface features (word NUMBER instead of MATCH).
4. A sum slip on the `the` row (1 + 0 instead of 4 + 0).
5. Not typing the winner or one-sentence answers.

## 8. Housekeeping

- No code written or run today.
- All toy sentences and numbers are hand-invented (copyright-free); nothing from the 2017 paper was shown.
- Stream-safety flag given at the open (terminal path, `cls`).
- **Next: Day 177.** Trigger phrase first. Then recap, then step 4b (the hand-over), then step 5 (formal phrasing).
