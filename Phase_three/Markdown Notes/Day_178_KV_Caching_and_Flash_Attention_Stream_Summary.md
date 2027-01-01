# Day 178 Stream Summary: KV Caching and Flash Attention

**Series:** AI Engineering for 365 Days
**Category:** Phase 3 → Transformer Architecture → Modern Improvements
**Steps this piece:** 3 (KV caching, Flash Attention, Mixture of Experts)
**Status at stream end:** Step 1 CLOSED. Step 2 in progress (problem and fix taught, last question NOT seen). Step 3 not started.

---

## 1. Opening

- Trigger phrase accepted first try.
- Stream-safety flag: the terminal prompt and tracebacks show the Windows user-folder path (includes the account name). Suggested `cls` before going live or cropping pasted output. No credentials came up.
- Recap with numbers on screen: the three attentions table and the dog chain.

| Attention | Where | QUERY from | KEYs and VALUEs from | Words covered? |
|---|---|---|---|---|
| Self-attention | Encoder (reader) | READ words | READ words | No |
| Masked self-attention | Decoder (writer) | WRITTEN words | WRITTEN words | Yes |
| Cross-attention | Decoder (writer) | WRITTEN (decoder) | READ (encoder output) | No |

Dog chain: QUERY [1, 5]; KEYs the [4,0], big [0,2], dog [1,3], runs [2,1]; RAW SCOREs [4, 10, 16, 7]; dog WEIGHT 0.9840; NEW VALUE [6.8901, 2.9960].

## 2. Zero-assumption check

Answer: has not met KV caching, Flash Attention, or MoE. All three are taught from scratch.

---

## 3. Step 1: KV caching (CLOSED)

**Problem (numbers first):** W_K = [[2, 0], [1, 1]].

| Word | Its list | KEY (the math) |
|---|---|---|
| le | [1, 2] | 1×2+2×1 = 4, 1×0+2×1 = 2 → [4, 2] |
| gros | [3, 1] | 3×2+1×1 = 7, 3×0+1×1 = 1 → [7, 1] |
| chien | [0, 2] | 0×2+2×1 = 2, 0×0+2×1 = 2 → [2, 2] |

Without a cache, `le`'s KEY was recomputed 3 times and came out [4, 2] every time: 6 KEYs computed, only 3 different.

**Re-explanation that landed (gradebook):** Ana 80+90 = 170, Ben 60+70 = 130, Cara 90+100 = 190. A student's total uses only that student's own marks, so recomputing it every time someone arrives gives the same answer again.

**Vocabulary note (his words):** the logic was easy, but the words (key, value, encoder, decoder) trip him. He wants them kept in use. Plain labels now go in brackets at first mention:

| Word | Plain label |
|---|---|
| encoder | the reader |
| decoder | the writer |
| QUERY | what a word asks |
| KEY | the label a word shows |
| VALUE | what a word hands over |
| RAW SCORE | the match number (QUERY · KEY) |
| KV cache | the saved list |

**Counting practice:**

| Question | His answer | Verdict |
|---|---|---|
| 5 words written: KEYs with cache | 1 | Right |
| 5 words written: KEYs without cache | 6, then 5 | 6 was an off-by-one (the word being written has no KEY yet); 5 right |
| Why is reusing a saved KEY safe? | "saves the decoder time" | That is the benefit, not the reason. Safe because recomputing would give the same answer |
| Total over 7 steps, no cache vs cache | 1+2+...+7 = 28 vs 1×7 = 7 | Both right, sums shown |

**Reusable test:** "Is it safe to save it?" → "Would recomputing give the same answer?" If yes, saving is safe.

**Payoff table (his numbers):**

| Words already written | KEYs, no cache | KEYs, with cache |
|---|---|---|
| 1 to 5 | 1, 2, 3, 4, 5 (total 15) | 1 each (total 5) |
| 1,000 steps | about 500,500 | 1,000 |

VALUEs follow the same counts.

**Formal phrasing (mapped):** "A KV cache stores the keys and values of previously generated tokens, so each decoding step computes them only for the newest token."

| Formal | Plain | His example |
|---|---|---|
| KV cache | the saved list of KEYs and VALUEs | le [4,2], gros [7,1] |
| previously generated tokens | the already-written words | le, gros, chien |
| decoding step | one round where the writer adds one word | writing word 3, then 4 |
| compute only for the newest token | work out only the newest word's KEY and VALUE | 1 KEY per step instead of 5 |

---

## 4. Step 2: Flash Attention (IN PROGRESS)

**Re-exposure (3-word self-attention):**

| Word | QUERY | KEY |
|---|---|---|
| word 1 | [2, 4] | [3, 1] |
| word 2 | [4, 2] | [2, 0] |
| word 3 | [0, 3] | [2, 1] |

Full RAW SCORE table (every QUERY against every KEY):

| | KEY 1 | KEY 2 | KEY 3 |
|---|---|---|---|
| QUERY 1 | 10 | 4 | 8 |
| QUERY 2 | 14 | 8 | 10 |
| QUERY 3 | 3 | 0 | 3 |

**Problem: the table is words × words.**

| Words | RAW SCOREs |
|---|---|
| 3 | 9 |
| 12 | 144 |
| 1,000 | 1,000,000 |

| Question | His answer | Verdict |
|---|---|---|
| 6 words | 6×6 = 36 | Right. Label slip: he wrote "square root of 6". 6×6 is 6 **squared**; square root undoes it (36 → 6) |
| 30 words | 30×30 = 900 | Right |
| 20 words, 200 words | 400 and 200×200 = 40,000; table multiplied by 100 | All right. He said the "100" was just his understanding and asked for a re-explanation |

**Why 10× the words makes a 100× table (accepted, "Ah, I see"):** every new word adds a row AND a column. 10× the words means 10× the rows and 10× the columns: 10 × 10 = 100. Check: 400 × 100 = 40,000. He said he understood the logic but not 100%. Step closed; it comes back as real numbers in code with one own-words check later.

**The fix taught (problem first, name second):** softmax only needs the numbers inside its own row.

| Step | Numbers (word 1) |
|---|---|
| RAW SCOREs (row 1) | [10, 4, 8] |
| softmax, WEIGHTs | [0.8789, 0.0022, 0.1189] |
| VALUEs | [4,2], [6,4], [1,0] |
| NEW VALUE | [3.6475, 1.7665] |

So finish one row (or one small block), then throw its scores away.

| Method | RAW SCOREs in memory at once (3 words) | At 1,000 words |
|---|---|---|
| Whole table | 9 | 1,000,000 |
| One row at a time | 3 | 1,000 |

**Name: Flash Attention.** The real one works on small blocks of the table rather than single rows, but the idea is the same: never hold the whole table at once.

Two honest facts:
- Every RAW SCORE is still computed. Total work does NOT shrink, only the memory held at one time.
- The answers are exactly the same. It is not an approximation, just the same maths in a smarter order.

**For chat:** "Flash Attention computes attention in small pieces, so the full words × words table never sits in memory, and the answers come out exactly the same."

**Where we stopped:** he got tired and stopped BEFORE reading the last message. That question (50 words: RAW SCOREs in memory at once with the whole table vs one row at a time; total computed over all 50 rows) is NOT seen and gets re-posted fresh next stream.

---

## 5. Still to do

| # | Item | Status |
|---|---|---|
| 2 | Flash Attention: re-post 50-word question, formal phrasing table, one own-words check | Next stream |
| 3 | Mixture of Experts (MoE) | Not started |
| | Dataset gap-fill | After Modern Improvements |
| | **Project 3** (basic transformer from scratch: translate simple sentences or generate short text) | After that |

**Count at stream end:** 2 steps left in Modern Improvements (finish Flash Attention, then MoE), then the dataset gap-fill, then Project 3.

## 6. Notes to carry

- Own-words cold checks pending (offer once, one line each): why a saved KEY is safe to reuse; why words × words grows so fast; the "squared vs square root" label; the three attentions side by side.
- No code was written or run today. No new files in Phase_three/Python_files.
- Copyright rule unchanged: everything today was hand-made numbers and toy examples. Nothing from the 2017 paper was shown.
