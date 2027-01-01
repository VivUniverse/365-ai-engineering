# Day 205 — Training Loop CLOSED, Generation Loop Opened (Stream Summary)

**Where:** Phase 3 (Deep Learning) → Project 3 (generate text, writer only, hand-invented toy text) → Step 6 CLOSED → Step 7 Category 1 CLOSED.
**Day number:** mid-stream he said "Day 207" once; the record and his final count = Day 205.

## Scoreboard

| Item | Status |
|---|---|
| Project 3 | 7 steps, **6 CLOSED**, **1 remaining** (Step 7) |
| Step 6 (training loop) | **CLOSED today.** Cat 4 (four steps in code) closed at exposure level; Cat 5 (many rounds, falling loss) closed |
| Step 7 (generate one word at a time) | Cat 1 (the loop) **CLOSED**. Cat 2 (decode in code + round-trip test) and Cat 3 (read the generated text) still ahead |
| Estimate | about one more stream (an estimate, not a promise) |

---

## 1. SGD refresher (Step 6, Category 4)

He said he knows SGD but can't explain it. Re-explained on the Day 185 loop (w 2, b 0, input 3, target 10, learning rate 0.05):

| Stage | What happens | The math |
|---|---|---|
| 1. Guess | model guesses | 2 x 3 + 0 = **6** |
| 2. Loss | one error number | (10 - 6)² = **16** |
| 3. Gradient (which way to turn, how hard) | one per learnable number | w **-24**, b **-8** |
| 4. Nudge | new = old - (LR x gradient) | w: 2 - (0.05 x -24) = **3.2**; b: 0 - (0.05 x -8) = **0.4** |
| 5. Check | guess again | 3.2 x 3 + 0.4 = **10.0** |

Key line: the gradient is negative, the rule subtracts it, minus a minus is a plus, so w goes UP. LR only sets the size of the move.

**Formal:** *"Stochastic gradient descent updates each parameter by subtracting the learning rate multiplied by its gradient."* (updates each parameter = w and b both change; subtracting = new = old - ...; learning rate = 0.05; its gradient = each number has its own.)

Adam (SGD plus a memory of past gradients per number) was mentioned once and skipped. Today's program uses plain SGD.

## 2. zero_grad

He remembered it from the MLP/RNN loops: clears the gradients so each round starts fresh. His word was "leak"; the sharper word is **accumulate**: backward ADDS onto whatever gradient is stored.

| EXAMPLE ONLY | w's stored gradient |
|---|---|
| Round 1 backward: -24 | -24 |
| Round 2 backward -6, no clearing | -24 + -6 = **-30** (a wrong mix) |
| Round 2 backward -6, cleared first | **-6** (correct) |

Test: backward adds, so clear first. In the loop it sits before backward.

## 3. reshape (new syntax, concept first)

Reshape re-cuts the **same numbers, in the same order,** into a new shape. The count of numbers must stay the same, so **multiply** the shape numbers; the totals must match.

- First guess was to ADD the shape numbers (2 + 3 = 5). Corrected: multiply. (My [2,2,3] -> [4,3] example had 2 + 2 = 2 x 2, which made adding look right. Owned.)
- [2,3,4] = 24 numbers: -> [6,4] works (24); -> [5,4] fails (20).
- His own check: [3,5,2] = 30: -> [15,2] works (30), -> [10,4] fails (40). **Both right.**
- Reading shapes from the right end: last number = numbers in ONE line (columns), middle = lines in a group (rows), first = how many groups. His "3 = dimensions" was loose: the 3 is how many groups.
- This is the Day 204 "lining up the quizzes": [3,2,9] -> [6,9].

**Formal:** *"Reshape returns a tensor with the same data and the same number of elements, but a different shape."*

## 4. The training program (Step 6, Category 4)

Four steps with bigger numbers:

| Step | Day 185 loop | Today's program |
|---|---|---|
| Guess | 6 | scores [8,9] |
| Loss | 16 | ONE number (average of 8 spot errors) |
| Gradient | w -24, b -8 | one for each of the 295 learnable numbers |
| Nudge | w 3.2, b 0.4 | all 295 nudged at once |

Shapes per round: 4 sentences each give scores [2,9]; `torch.stack` -> [4,2,9]; `.reshape(8,9)` -> [8,9]; targets [4,2] -> [8]. Check: 4 x 2 = 8 spots; 8 x 9 = 72 = 4 x 2 x 9.

The loop (bottom of the TinyWriter file; d_model 4, hidden 3, SGD lr 0.1):

```python
for round_number in range(1000):
    all_scores = []
    all_targets = []
    for sentence in sentences:
        ids = torch.tensor(sentence)
        input_ids = ids[:-1]                        # the shift: input
        target = ids[1:]                            # the shift: target
        scores = model(input_ids, position_list)    # STEP 1: FORWARD (guess) [2,9]
        all_scores.append(scores)
        all_targets.append(target)
    stacked_scores = torch.stack(all_scores)        # [4,2,9]
    stacked_targets = torch.stack(all_targets)      # [4,2]
    lined_scores = stacked_scores.reshape(8, 9)     # [8,9]
    lined_targets = stacked_targets.reshape(8)      # [8]
    loss = loss_fn(lined_scores, lined_targets)     # STEP 2: LOSS
    optimizer.zero_grad()                           # clear old gradients
    loss.backward()                                 # STEP 3: BACKWARD
    optimizer.step()                                # STEP 4: NUDGE
    if round_number % 100 == 0:
        print("round", round_number, "loss", loss.item())
```

**His real 5-round output:** learnable numbers **295** (hand count 214 + 36 + 45); shapes `[4,2,9] -> [8,9]` and `[4,2] -> [8]`; loss 2.5260 -> 2.4634 -> 2.4062 -> 2.3527 -> 2.3022 (falls every round). Round 0 landed at 2.53, above my "near 2" guess (ln 9 = 2.20); a random model's guesses aren't perfectly even.

Notes: he typed part of it, hit an error, deleted it (error line not sent; next time send the LAST line of the error before deleting). His Block builds the mask from `x.shape[0]`, so it adapts to a 2-spot input. I added the `#` to the 7 print lines in TinyWriter's forward for him (pure typing job).

"Why is each line there" (his question): answered with a what-breaks-without-it table: tools built once in `__init__` (else new random numbers every call and the optimizer can't see them); `for block in self.blocks` = Block 1's OUT is Block 2's IN; `for sentence` = one trip per sentence (the 4 in [4,2,9]); `for round_number` = one nudge per round.

## 5. Step 6, Category 5: many rounds, read the falling loss

Two edits to his file: `range(1000)` and print only when `round_number % 100 == 0` (`%` = the leftover after dividing, the calculator's `mod`). He pasted the two lines instead of typing them.

| Round | Loss |
|---|---|
| 0 | 2.5260 |
| 100 | 0.7953 |
| 200 | 0.7166 |
| 300 | 0.7048 |
| 400 | 0.7006 |
| 500 | 0.6986 |
| 600 | 0.6974 |
| 700 | 0.6966 |
| 800 | 0.6960 |
| 900 | 0.6956 |
| **Floor** | **0.6931** |

**Why a floor and not 0:** at spot 0 the model always sees "the" and the right word is cat, dog, frog or bird (4 equal choices): best share 0.25, error ln 4 = 1.3863. At spot 1 the error can reach 0. Average over 8 spots: (4 x 1.3863 + 4 x 0) / 8 = **0.6931**. Last loss 0.6956 = **near** the floor (0.0025 above). A loss BELOW 0.6931 on this data would mean a bug.

Why the curve flattens: first 100 rounds dropped the loss 1.73; rounds 800 -> 900 dropped it 0.0004. Smaller error = smaller gradient = smaller nudge (LR x gradient).

**Formal:** *"The training loss converges toward the irreducible error, because the word after 'the' is genuinely unpredictable."* (irreducible error = the 0.6931 floor; converges = falls in smaller and smaller steps; unpredictable = 4 equally likely right words.)

**Step 6 CLOSED.**

## 6. Step 7, Category 1: the one-word-at-a-time loop (generating)

Idea: give the model a start list, it guesses ONE next word, glue that word on the end, run again. Each round's output becomes the next round's input. **When generating, read the LAST line of the scores** (the quiz about the newest word); the biggest share gives the new ID.

| | Training (Step 6) | Generating (Step 7) |
|---|---|---|
| Goes into spot 1 | **7**, the real word | the model's **own pick** |
| Hidden right answer (target) | yes, [7,8] | none |
| Steps that run | guess, error, gradient, nudge | guess only (no learnable number changes) |

Why 2 rounds in the example: the model trained on lists up to 2 words long.

His answers: Q1 "which line do you read": answered both times with "the pick/ID line" (not the right idea); given plainly: line 1, the LAST line. Q2 (lists): structure right both times (each round's output feeds the next; his "round 3" = the final list). Numbers slipped both times because he reused numbers from a nearby table (first my 5/6 example, then my 7/8 answer table) instead of the question's own numbers (start [0], picks 3 and 4 -> [0] -> [0,3] -> [0,3,4]). Free note; test: numbers come from the question's own text. **Category 1 CLOSED.**

**Formal:** *"Autoregressive generation feeds each predicted token back in as input, and the next token is chosen from the logits at the last position."*

## 7. KV caching refresher (side question, Cat 1)

Re-exposed with Day 196 numbers: KEYs word 1 [1,2], word 2 [3,0], word 3 [1,1]; VALUEs [5,1], [2,6], [4,3]. Word 2's result with 2 words in the list = 0.9442 x [5,1] + 0.0558 x [2,6] = [4.8326, 1.2790], **identical** with 3 words (its share of word 3 is exactly 0). So old words' KEYs/VALUEs never change. Loop count without cache: 1 + 2 + 3 = 6 KEY+VALUE pairs; with cache (gradebook): 1 + 1 + 1 = 3. Cost: the gradebook grows one line per word (GPU memory = the desk). TinyWriter does NOT use a cache.

**Formal:** *"KV caching stores the key and value tensors of previously processed tokens, so each decoding step computes projections only for the newest token."*

## 8. Questions he asked and the answers

- **Am I learning this the wrong way / slow / average?** Cannot compare to other learners (no measurements). He is behind the roadmap calendar (it budgeted Phase 3 to about Month 5) because he builds every piece from scratch; that is not evidence of a wrong method. "I know it but don't get it" = two skills (recognizing a line vs saying why it is there / writing from blank). The type-along method trains recognition; writing programs trains production. Evidence from his record: Day 203 fixed his own wrong line; today missed reshape once, right the next question.
- **What after the series: machine-learning series or build projects?** My opinion, not a rule: his gap is writing from a blank file, and the roadmap's Phases 4-8 each end in a build; for AFTER the series I lean toward a build-driven series that pulls in theory when a project needs it. Nothing to decide now; he chose to trust the roadmap.
- **Is it normal for an 18-year-old to find this harder than at 16-17?** Cannot say what is normal. Memorizing small syntax pieces then vs understanding long dependent chains now are different skills; the task got harder. Exhaustion is the likeliest factor (205 days of streaming plus college; his best window is the first hour). Sleep, regular meals, water, stress and workload all affect concentration; if trouble concentrating persists when rested, mention it to a doctor (routine, not alarming).

## 9. Wins and slips

**Wins:** zero_grad recalled in his own words; reshape rule fixed in one round and both checks right; 295-number model trained, loss down 2.53 -> 0.6956; the generating-loop structure (output feeds next input) landed.
**Slips (facts, no penalty):** added shape numbers instead of multiplying (fixed at once); reused numbers from nearby tables twice; "which line to read" answered with the pick instead of the last line (given plainly).

## 10. Files

TinyWriter_Step5.py (in his "Project 3" folder) now holds the full training program (d_model 4, hidden 3, 295 learnable numbers, SGD lr 0.1, 1000 rounds, print every 100). The comment `# 4. THE LOOP: 5 rounds` still says 5 (cosmetic).

## 11. Next (Day 206)

7 steps, 6 closed, 1 remaining. Step 7: Cat 2 decode in code + round-trip test; Cat 3 read the generated text. After that Project 3 is CLOSED and Phase 3 is complete; Phase 4 (RAG Architect) is next on the roadmap. Remember: fresh brain first hour, NEW thing first.
