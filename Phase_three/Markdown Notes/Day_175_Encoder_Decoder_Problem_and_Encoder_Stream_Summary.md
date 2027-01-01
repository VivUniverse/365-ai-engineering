# Day 175: Encoder-Decoder, the Problem and the Encoder (Stream Summary)

**Suggested stream title:** Transformer Architecture: Encoder-Decoder (Day 175/365) | AI Engineering for 365 Days [Horizontal Stream]

**Category:** Phase 3 → Transformer Architecture → Encoder-Decoder and Cross-Attention
**Result:** steps 1 and 2 of 5 CLOSED. Stopped tired by your call; honored.

All toy sentences and numbers were hand-invented, so the copyright-free rule is covered. Nothing from the 2017 paper was shown.

---

## 1. Opening recap (Day 174, positional encoding CLOSED)

| What | Your number |
|---|---|
| Wheel speeds (4 wheels) | 1, 0.1, 0.01, 0.001 |
| Wavelengths (6.28 / speed) | 6.28, 62.8, 628, 6280 |
| sin = HEIGHT, cos = SIDEWAYS | HEIGHT in even spots, SIDEWAYS in odd spots |
| Your run (2 positions, 4 wheels) | shape `[2, 8]` |
| 8 wheels, 20 words | shape `[20, 16]` |

Stream-safety flag raised at the open: type `cls` before going live, and crop the Windows user-folder path out of any pasted terminal output unless you have decided it is fine to be public.

---

## 2. The five steps of this piece

| Step | What | Status |
|---|---|---|
| 1 | The problem | CLOSED |
| 2 | The reader (the ENCODER) | CLOSED |
| 3 | The writer (the DECODER) | NEXT |
| 4 | The look-back (CROSS-ATTENTION) | open |
| 5 | Formal phrasing | open |

---

## 3. Step 1: the problem (CLOSED)

Everything built so far reads ONE sentence. Translation has TWO: the one being READ and the one being WRITTEN.

Toy pair: READ `the black cat sleeps`, WRITTEN `el gato negro duerme`.

| Writing step | Already written | Next word needed | Where the answer lives |
|---|---|---|---|
| 1 | (nothing) | el | the READ sentence |
| 2 | el | gato | "cat" in the READ sentence |
| 3 | el gato | negro | "black" in the READ sentence |
| 4 | el gato negro | duerme | "sleeps" in the READ sentence |

The writer's own "already written" words have no information about cats, blackness or sleeping. Self-attention only mixes words from the same sentence, so it cannot supply the next word. The answer lives in the OTHER sentence.

**Your answers**
- Question 1: "No, it cannot find 'negro' by looking at 'el gato'." RIGHT. You also said it matches a word, which is the idea we build in step 4 (QUERY = ASKS, KEY = MATCHED, VALUE = HANDED OVER). Fix: it does not look at a "next word" in its own sentence (that word does not exist yet); it looks in the READ sentence, at "black".
- Question 2 (`the dog runs` → `el perro corre`, writer has written "el", needs "perro"): your first sentence was right (the READ sentence holds the answer), but your second sentence named the WRITTEN sentence. Wrong-word slip, right idea. Correct: look at the READ sentence, at the word "dog".
- Side question: el perro corre is Spanish ("the dog runs"). Right.

---

## 4. Step 2: the reader, the ENCODER (CLOSED)

READ sentence `the black cat sleeps`: each word starts as its own list. After self-attention, each list carries its neighbors:

| Word | Before reading | After reading |
|---|---|---|
| the | just "the" | knows it points at "cat" |
| black | just "black" | knows it describes "cat" |
| cat | just "cat" | knows it is black and is the one sleeping |
| sleeps | just "sleeps" | knows who sleeps: the cat |

**ENCODER = the reader.** It runs the READ sentence through the tools you already built, once, up front, and hands back one context-aware list per word.

**Where the tools go (the order):**

| Order | What happens | Tool you already built | Shape |
|---|---|---|---|
| 1 | each word becomes its embedding list | embeddings | [4, d_model] |
| 2 | the position list is ADDED to the embeddings | positional encoding | [4, d_model] |
| 3 | every word looks at every word and mixes | self-attention (Q/K/V, multi-head, W_O) | [4, d_model] |
| Out | one context-aware list per word | the result | [4, d_model] |

Why this order: self-attention is order-blind (Day 174), so the position list must be on the numbers BEFORE W_Q, W_K, W_V touch them. The shape never changes: lists in = lists out, each d_model long, because W_O is d_model x d_model.

**Your answers**
- "The encoder reads the words and writes it; tools are self-attention and positional encoding." Tools RIGHT. Free note: the encoder does NOT write anything. Its output is lists of numbers. Writing the new sentence is the decoder's job (step 3).
- You asked WHERE the tools are implemented. Good question; answered with the order table above.
- 3-word question (`the dog runs`): you said you did not know and did not want to guess. Honored. Answer: 3 lists out, each d_model long, each carrying numbers from the other words.
- 6-word, d_model 14 question: you guessed "6 lists, knows the words beside it." 6 lists RIGHT. Missing: each list is 14 long, and each list knows EVERY word in the sentence, not just neighbors. Free note on "beside it": self-attention does not use distance, it uses the WEIGHT from the match (dot-product RAW SCORE), so a far word can get a big WEIGHT and a neighbor a tiny one.

---

## 5. Re-exposure you asked for (not a from-scratch lesson)

### Row 2: the position list is ADDED (2 wheels, speeds 1 and 0.01, embeddings invented)

| Word | Embedding | + Position list (TURN = position x speed) | = with_position |
|---|---|---|---|
| the (position 0) | [0.5, -1.0, 2.0, 0.0] | [0, 1, 0, 1] (TURN [0, 0]) | [0.5, 0.0, 2.0, 1.0] |
| dog (position 1) | [1.5, 0.5, -0.5, 1.0] | [0.84, 0.54, 0.01, 1.00] (TURN [1, 0.01]) | [2.34, 1.04, -0.49, 2.00] |
| runs (position 2) | [-1.0, 2.0, 1.0, 0.5] | [0.91, -0.42, 0.02, 1.00] (TURN [2, 0.02]) | [-0.09, 1.58, 1.02, 1.50] |

Math for "dog": 1.5 + 0.84 = 2.34, 0.5 + 0.54 = 1.04, -0.5 + 0.01 = -0.49, 1.0 + 1.00 = 2.00. Shape [3, 4] in, [3, 4] out. Code line: `with_position = position_list + embeddings`.

### Row 3: self-attention for ONE word (your Day 159 numbers, unscaled)

| Step | The math | Result |
|---|---|---|
| RAW SCORES (QUERY of word 1 · each KEY) | [2,4]·[3,1] = 2x3 + 4x1 = 10; [2,4]·[2,0] = 4 + 0 = 4; [2,4]·[2,1] = 4 + 4 = 8 | [10, 4, 8] |
| WEIGHTS (e^ each, divide by the SUM) | softmax of [10, 4, 8] | [0.8789, 0.0022, 0.1189] |
| CONTRIBUTIONS (WEIGHT x VALUE) | 0.8789 x [4,2] = [3.5156, 1.7578]; 0.0022 x [6,4] = [0.0132, 0.0088]; 0.1189 x [1,0] = [0.1189, 0] | three lists |
| NEW VALUE (add them) | 3.5156 + 0.0132 + 0.1189 = 3.6477; 1.7578 + 0.0088 + 0 = 1.7666 | [3.6477, 1.7666] |

The computer printed [3.6475, 1.7665]; the gap is only rounding. Multi-head repeats this once per head, `torch.cat` joins the heads, W_O mixes them back to d_model long.

---

## 6. What CLOSED today

- Step 1: why self-attention alone cannot write a translation (the answer lives in the READ sentence).
- Step 2: the encoder = embeddings + position list added + self-attention, shape unchanged, every word knows every word.

## 7. What is NEXT

- Step 3: the writer, the DECODER. New word, so it gets taught on a small familiar table first. The writer produces the new sentence one word at a time and must not peek at words not yet written.
- Step 4: the look-back, CROSS-ATTENTION. QUERY from the word being written; KEY and VALUE from the READ sentence's encoder output. Same chain you already know.
- Step 5: formal phrasing mapped onto the tables.

**Remaining before Project 3 (3 pieces):** (1) encoder-decoder/cross-attention, 3 steps left; (2) modern improvements (Flash Attention, KV caching, MoE); (3) Dataset gap-fill. Then Project 3.

## 8. Method notes from today

- "Earlier work, not re-taught" is NOT enough on its own. When I flag earlier work, bring it back as a short re-exposure with real numbers on screen. Do it from scratch only when you ask for a refresher.
- "I do not want to guess" is honored: answer plainly, then re-pose on new numbers.
- Stopped after about 50 minutes of new material: a tired stop, not a conceptual gap.

## 9. Still open (offer once each, your call)

- Which file holds the Day 174 `with_position` code (`Positional_encoding_practice_three.py` or `_four.py`).
- Own-words restatements pending: what the slow wheel does to the KEY, why the shrink goes before softmax, the full chain.
- Tidy the three stale comments in `Chain_Practice_One.py`; rename `Multihead_Practice_Three.py` to Two; output of `Multihead_Practice_One.py`.
- Parked: Day 149 `probability[0,0]` trace, Day 148 `loss_fn(scores, target)` in your words, Day 146 leftovers, `Self_attention_one.py` (never typed), Dataset class (`__len__`, `__getitem__`).
