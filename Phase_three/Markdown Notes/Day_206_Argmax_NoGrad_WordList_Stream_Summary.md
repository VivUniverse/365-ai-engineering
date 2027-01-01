# Day 206 Stream Summary: argmax, torch.no_grad(), `with`, and the Word List in Code

**Series:** AI Engineering for 365 Days | **Path:** Phase 3 -> Project 3 (generate) -> Step 7 (generate text one word at a time and check it)
**Trigger:** "SENSEII, I'm live!!" accepted on the first try.

---

## 1. Recap at the open (real numbers)

| Item | Value |
|---|---|
| Learnable numbers in TinyWriter(9, 4, 3) | 295 |
| Loss after 1000 rounds | 2.5260 (round 0) -> 0.6956 (round 900) |
| The floor (lowest loss this data allows) | 0.6931 (landed 0.0025 above it) |
| Project 3 steps | 7 total, 6 closed, 1 remaining (Step 7) |

The generating loop (Step 7, Category 1): start list of IDs -> run the model -> read ONE line of the scores -> the biggest share gives the new ID -> glue it on -> repeat. KV cache (the gradebook): 6 pairs without it over 3 rounds, 3 with it.

## 2. What he told Claude today

- After a good night's sleep the concepts are landing much better. The syntax is still hard to read.
- Numbers and shapes from earlier streams (like "[3, 9]") confuse him because he cannot recall where they came from. **Rule adopted: every number and shape gets its source written beside it.**
- **His new teaching idea, adopted:** when a concept is explained, show the lines of code that do that job right next to it, so theory and syntax land together. He reads and explains the lines; no typing reps mid-theory.

## 3. Category 1 re-test: which line gives the new word? (CLOSED for good)

- Question 1 (scores [3, 9]): he answered "3". The 3 is HOW MANY lines, not a line number. Lines are 0, 1, 2, so the answer is line 2.
- Question 2 (fresh numbers, list [0, 5], scores [2, 9]): **line 1, correct.** His test: "2 minus 1".
- **Reusable TEST:** the last line number = number of lines - 1.
- WHY: line 0 has seen "the" only, and its quiz (what comes after "the") is already answered in the list by "frog". Line 1 has seen the whole list, and nothing is written after it yet.

```python
scores = model(ids)                # shape [2, 9] for the list [0, 5]
last_line = scores[len(ids) - 1]   # his test as code: lines minus 1 -> line 1
last_line = scores[-1]             # same line; -1 means "the last one"
```

Formal phrasing: "The next token is chosen from the logits at the last position."

## 4. Category 2, piece 1: `argmax` (taught from scratch, CLOSED)

- `.argmax()` = the SPOT (index) of the biggest number. `.max()` = the biggest number itself (the VALUE).
- EXAMPLE ONLY: `[3.0, 9.0, 1.0, 5.0]` -> `argmax()` = 1, `max()` = 9.0.
- His question: `[2.0, 0.5, 8.0, 3.0, 6.0]` -> **argmax 2, max 8.0. Both right**, with the right reason.
- Why it gives the word's ID: the line of 9 scores has one score per word, in word-list order, so the spot of the biggest score IS the word's ID.

```python
last_line = scores[-1]               # last line: 9 scores
new_id = last_line.argmax().item()   # spot of the biggest score = the new word's ID, as a plain number
```

Formal phrasing: "argmax returns the index of the maximum value."

## 5. Category 2, piece 2: `torch.no_grad()` (taught from scratch, CLOSED)

- While training, PyTorch takes **notes** on every calculation so the backward pass can run them in reverse (the computation graph). Generating only guesses (no loss, no backward, no nudge), so the notes are never read and cost memory and time.
- `with torch.no_grad():` = inside this block, stop taking notes. The number does not change.
- EXAMPLE ONLY: w = 4.0, x = 5.0 -> 20.0 both with and without notes; `y.requires_grad` True outside, `z.requires_grad` False inside.
- His question: w = 7.0, x = 2.0 -> **z = 14.0, no_grad does not change it; the reason (notes are wasted memory/compute when generating) was right.**
- Wording fixes: "reverse engineer" means working out how a finished thing was built; the backward pass RUNS THE NOTES IN REVERSE. PyTorch takes the notes, not the model.

```python
with torch.no_grad():                        # generating: guess only, no backward, no nudge
    scores = model(ids)                      # forward pass, no notes taken
    new_id = scores[-1].argmax().item()      # last line -> argmax
```

Formal phrasing: "During inference, gradient computation is disabled to save memory and compute."

## 6. Side refresher: the `with` keyword (CLOSED at exposure level)

- `with` = set something up, run the indented lines, then ALWAYS undo the setup when the indent ends (even on an error). Same idea as `with open(...)` closing a file by itself.
- Stage table (w = 4.0, x = 5.0): `y = w * x` notes ON -> `with torch.no_grad():` notes OFF -> `z = w * x` notes OFF -> indent ends, notes back ON -> `q = w * x` notes ON. Number is 20.0 every time.
- Behind the scenes: `__enter__` (setup) and `__exit__` (undo), the dunder methods from earlier. `no_grad` needs no `as`, since nothing is handed back.

Formal phrasing: "The `with` statement runs a context manager: setup on entry, cleanup on exit, guaranteed even if an exception occurs."

## 7. Category 2, piece 3: the word list in code (CLOSED)

Two dictionaries (a dictionary: give it a key, get back the value; NOT the same idea as attention KEY/VALUE) and two functions:

| Function | Goes IN | Dictionary used | Comes OUT |
|---|---|---|---|
| `encode` | words | `word_to_id` | numbers |
| `decode` | numbers | `id_to_word` | words |

Word list: the 0, cat 1, sleeps 2, dog 3, runs 4, frog 5, jumps 6, bird 7, sings 8.

- `decode([0, 3, 4])` = **"the dog runs"**. He guessed the words from memory (not the real ones): the rule is that the word list now sits on screen next to every question, and he is never graded on recalling which number is which word.
- Dictionary choice: he said `decode` uses `id_to_word` because it "has both keys and values". Sharpened: BOTH dictionaries hold all 9 words and numbers; the DIRECTION decides.
- `encode("the bird sings")` = [0, 7, 8]. He swapped the two dictionary names (direction was right).
- Fresh numbers: `encode("sleeps cat")` with {cat 1, sleeps 2} -> **[2, 1], right dictionary, right order.** Swap fixed.
- **Reusable TEST:** what goes IN must be the keys of the dictionary you use. Wrong dictionary = a KeyError (the error is the clue).

Formal phrasing: "decode performs an inverse lookup from token IDs to tokens"; "encode maps tokens to token IDs using the vocabulary."

## 8. His file (shown to Claude)

He pasted his full training program (Block, TinyWriter, 4 sentences, 1000 rounds, prints every 100). No private content in it. One real line to use going forward: `scores = model(input_ids, position_list)`. TinyWriter.forward takes TWO things: the IDs and the position list.

## 9. Category 2, piece 4: cutting the position list (TAUGHT, question NOT answered)

- His `position_list` has 2 rows, and `x = x + position_list` needs one row per word. Generating starts with 1 word, so cut: `rows = position_list[:len(ids)]` = keep the first len(ids) rows.
- 1 word -> `[:1]` -> shape [1, 4]. 2 words -> `[:2]` -> shape [2, 4].
- Without the cut, PyTorch does NOT error: it stretches x from [1, 4] to [2, 4], runs, and gives wrong numbers. The sneaky kind of bug.
- The model was trained on lists of at most 2 words, so the list going IN never gets longer than 2. Start [0] -> 2 rounds -> 3-word final list.
- **Unanswered when he stopped (to be re-posted fresh with NEW numbers):** position list shape [6, 4], 3 words in `ids`, `rows = position_list[:len(ids)]`: shape and rows kept? Claude's answer, not his: shape [3, 4], rows 0, 1, 2.

Formal phrasing: "The positional encodings are sliced to the sequence length."

## 10. Status at the end of the stream

| Project 3 (GENERATE) | Status |
|---|---|
| Steps 1-6 | CLOSED |
| Step 7 Category 1 (the loop) | CLOSED (re-test passed on fresh numbers) |
| Step 7 Category 2 (decode in code + round-trip test) | argmax CLOSED, no_grad + with CLOSED, word list in code CLOSED, position-list cut taught (question owed), round-trip test + generate program NOT started |
| Step 7 Category 3 (read the generated text) | NOT started |

Count: 7 steps, 6 closed, 1 remaining. Estimate (an estimate only): about one more stream to finish Project 3. After that: Phase 3 complete, Phase 4 (RAG Architect) next.

## 11. Next stream (Day 207) at a glance

1. Opener, trigger, short recap with numbers.
2. Re-post the position-list cut question on NEW numbers.
3. Claude writes the generate program (his TinyWriter + training loop, word dictionaries, `encode`/`decode`, the generate loop with `no_grad`, the cut position list, argmax, and print lines). He runs it and sends code AND output, then explains what happens inside.
4. Round-trip test: `decode(encode("the frog jumps")) == "the frog jumps"`.
5. Category 3: read the generated text.
6. Cold check owed: [7, 3] data into `nn.Linear(3, 10)` -> [7, 10], 30 + 10 = 40 learnable numbers.
