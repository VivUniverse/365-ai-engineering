# Day 207 Stream Summary: Making the Writer Write

**Where this sits:** Phase 3 (Deep Learning) → Project 3 (generate) → Step 7 → Category 2 (decode in code + the program)

**Headline:** Your 295-number TinyWriter, trained by you from scratch, generated a sentence on its own: **"the bird sings"**.

---

## 1. Count at the end of the stream

| Item | Status |
|---|---|
| Project 3, Steps 1-6 | CLOSED |
| Step 7, Cat 1: the generating loop | CLOSED (Day 206) |
| Step 7, Cat 2: argmax, no_grad + `with`, word list in code | CLOSED (Day 206) |
| Step 7, Cat 2: position-list cut | **CLOSED today** |
| Step 7, Cat 2: round-trip test (Part A) | **CLOSED today** |
| Step 7, Cat 2: the generating program (Part B) + shape trace | **CLOSED today** (shape trace at exposure level) |
| Step 7, Cat 3: read the generated text | **CLOSED tonight** (exposure level: explained, with every question answered in the message, no quiz) |
| **Project 3 (generate)** | **CLOSED** |
| **Phase 3** | **COMPLETE** |

Project 3 is CLOSED (Cat 3 was covered at exposure level the same night). Phase 3 is complete. Phase 4 (RAG Architect) starts Day 208.

---

## 2. The position-list cut (CLOSED)

**Problem:** generating starts with ONE word, but `position_list` has 2 rows. Without a cut, `x + position_list` silently stretches 1 line into 2: it runs, no error, wrong numbers.

**Code:**
```python
rows = position_list[:len(ids)]   # [:n] = keep the first n rows; n = words in the list right now
scores = model(ids, rows)         # one position row per word going in
```

**Your answer (all correct):** position_list rows [0,1] and [0.8,0.5] kept by `[:2]`; x = [[5,6],[7,8]]:

| Word | Adding | Result |
|---|---|---|
| word 0 | [5,6] + [0,1] | [5,7] |
| word 1 | [7,8] + [0.8,0.5] | [7.8,8.5] |
| shape | | [2,2] (2 lines × 2 numbers) |

**TEST:** count the lines on both sides of the `+`. They must match.

**Formal phrasing:** "The positional encodings are sliced to the current sequence length before being added to the embeddings."

---

## 3. The word list in code, Part A (CLOSED)

Two dictionaries that are **mirror images** of each other:

| Direction | Dictionary | Ask with → get back |
|---|---|---|
| encode (words → numbers) | `word_to_id` | word → number |
| decode (numbers → words) | `id_to_word` | number → word |

**Your real output:**
```
[0, 5, 6]            <- encode("the frog jumps")
the cat sleeps       <- decode([0, 1, 2])
True                 <- decode(encode("the bird sings")) == "the bird sings"
```
You also answered `encode("the dog runs")` = [0, 3, 4], asking `word_to_id`, and `decode` of that list gives "the dog runs", asking `id_to_word`.

**Why the round trip shows True:** every pair in `word_to_id` appears reversed in `id_to_word`. One wrong pair (for example `3: "cat"`) would show False. That is what the test catches.

**Formal phrasing:** "Decode is the inverse of encode; a round-trip check confirms the vocabulary mappings are consistent."

---

## 4. The generating loop, Part B (ran, real output)

```python
generated = torch.tensor([0])                    # start list: ONE word, "the" (ID 0)

with torch.no_grad():                            # stop taking notes; undone when the indent ends
    for round_number in range(2):                # 1 word -> 2 words -> 3 words
        rows = position_list[:len(generated)]    # the cut
        scores = model(generated, rows)          # guess step ONLY: no loss, no target
        new_id = scores[-1].argmax().item()      # last line = quiz about the newest word; argmax = spot of the biggest score
        generated = torch.cat([generated, torch.tensor([new_id])])   # glue the new ID on the end

print("text:", decode(generated.tolist()))
```

**Your real output:**
```
round 0 | list going IN: [0] | scores shape: torch.Size([1, 9])
   picked ID: 7 -> bird
round 1 | list going IN: [0, 7] | scores shape: torch.Size([2, 9])
   picked ID: 8 -> sings
final list: [0, 7, 8]
text: the bird sings
```

| Piece | Plain words |
|---|---|
| `torch.cat([a, b])` | glue two lists end to end (existing dimension; `stack` makes a new one) |
| `.tolist()` | tensor → plain Python list, because the dictionary keys are plain numbers |

The training lines matched Day 205 exactly (295 learnable numbers; loss 2.5260 → 0.6956; floor 0.6931), because `torch.manual_seed(42)` makes every run start the same.

---

## 5. The shape trace through TinyWriter(9, 4, 3)

9 = the words in the word list; 4 = d_model; 3 = hidden (only exists inside the feed-forward); n = words going in.

| # | Step | Round 0 (n = 1) | Round 1 (n = 2) |
|---|---|---|---|
| 1 | `ids` going in | [1] | [2] |
| 2 | `self.embeddings(ids)` | [1,4] | [2,4] |
| 3 | `x + position_list` (after the cut) | [1,4] | [2,4] |
| 4 | q, k, v = Linear(4,4) | [1,4] each | [2,4] each |
| 5 | `raw = q @ k.T` | [1,1] | [2,2] |
| 6 | scale, mask, softmax | [1,1] | [2,2] |
| 7 | `attended = weights @ v` | [1,4] | [2,4] |
| 8 | norm1, ff1 (4→3), relu, ff2 (3→4), norm2 | [1,4] | [2,4] |
| 9 | second Block | [1,4] | [2,4] |
| 10 | `output_layer` = Linear(4,9) | [1,9] | [2,9] |
| 11 | `scores[-1]` | [9] | [9] |

**THE TEST (so you never recall a shape again):**
1. LINES = n (the words going in) all the way through.
2. NUMBERS PER LINE = d_model until `output_layer`, then the word-list size.
3. The one exception: `raw` and `weights` are n × n (words looking at words).

Round 0, step 6: `weights` = [[1.0]] (one word can only look at itself). Round 1: `weights` row 0 = [1.0, 0.0] because the causal mask hides word 1 from word 0.

**Practice question, told plainly (you were exhausted):** `TinyWriter(12, 6, 5)`, n = 4 → embeddings [4,6]; raw [4,4]; scores [4,12].

**Detail to keep:** `k.T` is a flipped view used only inside the one multiplication; `k` itself never changes. Q [3,2] @ K.T [2,3] gives [3,3].

**Formal phrasing:** "The sequence length is preserved through the transformer blocks, and the output projection maps d_model to the vocabulary size."

---

## 6. Formal phrasing, mapped word by word

| Formal words | In your program |
|---|---|
| positional encodings sliced to sequence length | `position_list[:len(ids)]` |
| inverse mapping | `id_to_word` mirrors `word_to_id` |
| round-trip check | `decode(encode(text)) == text` |
| autoregressive generation | each picked ID is glued on and fed back in |
| argmax over the logits at the last position | `scores[-1].argmax()` |
| inference without gradient tracking | `with torch.no_grad():` |
| sequence length preserved; output projection d_model → vocab | the shape trace, steps 2-10 |

---

## 7. Step 7, Category 3: reading the generated text (CLOSED at exposure level)

Reading the text means checking it against what training taught. Your output: `the bird sings` = [0,7,8] (the 0, bird 7, sings 8).

### Reading 1: is it a real sentence?
Yes. [0,7,8] is the 4th training sentence ([0,1,2], [0,3,4], [0,5,6], [0,7,8]). With only 4 sentences, a good output is one of those 4. Something like "the bird runs" ([0,7,4]) would be a bug.

### Reading 2: why "bird" and not cat, dog or frog?

| Item | Real numbers | Source |
|---|---|---|
| Right next words after "the" | cat, dog, frog, bird, once each | the 4 sentences |
| Best share the model can give each | 1 ÷ 4 = 0.25 | 4 equally likely words |
| Error at that quiz | ln 4 = 1.3863 | your Day 205 floor |
| How the floor appears | (4 quizzes × 1.3863 + 4 quizzes × about 0) ÷ 8 = 0.6931 | 8 quizzes = 4 sentences × 2 spots |

Four words are tied near 0.25, and `argmax` takes whichever is a hair bigger. That hair comes from the random start fixed by `torch.manual_seed(42)`. "Bird" is luck of the seed, not "bird is better". A different seed would likely give a different first word.

### Reading 3: why "sings" is certain
In training, "bird" is followed by "sings" every time (1 out of 1), so the best share is about 1.0. Your loss 0.6956 sits 0.0025 above the floor 0.6931. Over the 8 quizzes that is about 0.02 of extra error, so each of the 4 "after the first word" quizzes has an error of at most about 0.005, a share of about 0.995 or higher. (My arithmetic from your numbers, not printed.)

### Same text every run
`argmax` has no randomness and the seed fixes the training, so the same weights give the same text every run. **Sampling** (`torch.multinomial`) would pick randomly in proportion to the shares: the first word would vary among the four at about 25% each, the second would stay at about 99.5%. Real chatbots usually sample.

### Formal phrasing

| Formal words | Your run |
|---|---|
| greedy decoding | `argmax` every round |
| deterministic output | same text every run (seed fixed, no randomness) |
| the model learned the training distribution | after "the": four words near 0.25 each; after a first word: its own verb near 1.0 |
| greedy vs sampling | `argmax` takes the top share; sampling picks by share |

### Optional code (not yet run)
Inside the Part B loop, right after `scores = model(generated, rows)`:
```python
shares = torch.softmax(scores[-1], dim=-1)               # last line's scores -> shares that add to 1
print("   shares:", torch.round(shares, decimals=3))     # round to 3 decimal places
```
The 9 shares come in word-list order: the 0, cat 1, sleeps 2, dog 3, runs 4, frog 5, jumps 6, bird 7, sings 8.

Expected (arithmetic, NOT run): round 0 shows spots 1, 3, 5, 7 near 0.25 with bird (7) a hair on top; round 1 shows spot 8 (sings) near 0.99. Send the real output to check this.

**Next:** Phase 4 (RAG Architect: vector databases, embeddings, chunking, hybrid search, GraphRAG, RAG evaluation).

## 8. Housekeeping

- Your last run used `TinyWriter_Step5.py`, which now holds the training code plus Part A and Part B. Save As `TinyWriter_Step7.py` when you next touch it.
- The comment `# 4. THE LOOP: 5 rounds` should say 1000 rounds (light fix, changes no numbers).
