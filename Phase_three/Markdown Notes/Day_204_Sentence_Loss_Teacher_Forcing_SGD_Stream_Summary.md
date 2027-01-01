# Day 204: Sentence Loss, Teacher Forcing, Lining Up Quizzes, and the SGD Optimizer

AI Engineering for 365 Days | Phase 3 (Deep Learning) → Project 3 (generate) → Step 6 (training loop)

---

## Where things stand after Day 204

| | Count |
|---|---|
| Project 3 steps | 7 total, 5 closed, **2 remaining** (Step 6 in progress, Step 7 not started) |
| Step 6 categories | 5 total: **1, 2 and 3 CLOSED**, 4 in progress, 5 not started |
| Step 7 categories | 3, not started |
| Estimate (labeled an estimate) | about 3 more streams, Days 205-207 |

Files typed today: none. Today was all concepts plus calculator work (screenshots).

---

## 1. Recap at the open (numbers on screen)

- **Step 5 CLOSED:** TinyWriter ran, scores shape [3,9], shares sum 1.0, count 131 (Blocks 86 + embedding TABLE 18 + output layer 27).
- **The four steps** (Day 185 loop: w 2, b 0, input 3, target 10, lr 0.05):

| # | Step | Real numbers |
|---|---|---|
| 1 | forward pass (the guess step) | 2 × 3 + 0 = 6 |
| 2 | loss (the error step) | (10 − 6)² = 16 |
| 3 | backward pass (the gradient step) | gradient w = −24, b = −8 |
| 4 | optimizer step (the nudge step) | w 2 → 3.2, b 0 → 0.4 |

- In TinyWriter only step 2's formula changes, to cross-entropy.
- Cross-entropy for ONE spot: scores [2,1,3] → shares 0.2447, 0.0900, 0.6652 → right word ID 1 → error = −ln(0.0900) = 2.4076.
- ln = the undo of "e to the power". ln 0.5 = −0.6931, so the error is 0.6931.

---

## 2. Category 2: loss on a whole sentence (CLOSED)

### The frog check (the question left unanswered on Day 203)
"the frog jumps" = IDs [0, 5, 6].

| Part | Your answer | Result |
|---|---|---|
| Input and target using the shift | input [0, 5], target [5, 6] | CORRECT |
| Error at spot 0 (share 0.25) | ln(0.25) on the calculator | right idea, sign not flipped yet |
| Error at spot 1 (share 0.10) | ln(0.1) on the calculator | right idea, sign not flipped yet |
| Add and average | added both ln numbers (−3.6889), then pressed **Mod 2** | wrong button: Mod is the leftover after whole 2s, not the average |

Final numbers (given plainly when you chose to move on):

| Spot | Share on the right word | Error = −ln(share) |
|---|---|---|
| 0 | 0.25 | 1.3863 |
| 1 | 0.10 | 2.3026 |
| Average | (1.3863 + 2.3026) / 2 | **1.8444** |

That one number goes into the backward pass exactly where the 16 sat on Day 185.

### Calculator how-to (Windows Calculator, Scientific mode)
- `CE` clears a stuck operation on the top line (yours showed "0.25 Mod ln(0.25)").
- Type the share first, then press `ln`.
- Flip a sign with `+/−`, or with `0 −` then `=` (you got 1.3863 this way, and it works just as well).
- The average = the sum of the errors, `÷` the number of spots, `=`.
- `ln` is the natural log. `log` is base 10: the wrong button.

### Progress
Last stream you said you did not know how to do the calculator part. Today you ran `ln` on both shares, added them in one expression, and fixed the sign yourself, all with screenshots.

You said you understood the gist and the math behind it, and asked to save time. Conceded in one line, and the step was closed.

---

## 3. Teacher forcing (taught, and CLOSED)

**Plain version:** in training the model is fed the REAL words from the text, never its own guesses. In generating (Step 7) it feeds its OWN pick back in.

Example: "the bird sings" = [0, 7, 8], input [0, 7], target [7, 8]. At spot 0 the model guessed "cat" (ID 1), which is wrong.

| | Where the ID at spot 1 comes from | ID |
|---|---|---|
| Training | spot 1 of the REAL input list [0, 7] | **7** (bird) |
| Generating | the model's own guess at spot 0 | **1** (cat) |

**Your answers:**
- Your REASON was right: "in training a model only gets the ground truth, it does not get its own predictions, which could be wrong." That is the definition of teacher forcing in your own words.
- You first said ID 0 for training. That is the spot-counting slip: ID 0 sits at spot 0, ID 7 sits at spot 1 (spots start at 0).
- For generating you first said "bird." That belongs to the training case.
- Then you said **cat, ID 1**, which is right.
- Wording note (my fault): "Step 7" (a project step) and "spot 1" (a position) sounded alike. From now on, "step" means a project step and "spot" means a position in a sentence.

**For chat:** "In training the model gets the real words, in generating it gets its own words."

**Formal phrasing, mapped word by word:** "Teacher forcing is a training strategy in which the model receives the ground-truth previous tokens as input at each step, rather than its own predictions."
- ground-truth previous tokens = the real words, the input list [0, 7]
- as input at each step = every spot gets one
- rather than its own predictions = the wrong "cat" never goes in during training

---

## 4. Category 3: lining up the quizzes (CLOSED)

Re-exposure, 4 sentences, batch 2 (a batch is a small group handled together):

| Pass | Input (shape [2,2]) | Target (shape [2,2]) |
|---|---|---|
| 1 | [[0,1],[0,3]] | [[1,2],[3,4]] |
| 2 | [[0,5],[0,7]] | [[5,6],[7,8]] |

**The new idea:** every spot is its own little quiz (one line of 9 scores plus one right ID). Before the loss runs, all the quizzes are lined up in ONE list. This is called flattening: the sentences and spots merge into one long list.

| | Before | After lining up |
|---|---|---|
| scores | [2, 2, 9] | **[4, 9]** |
| target | [2, 2] | **[4]** |

The loss averages the errors of all quizzes into ONE number, like the 1.3863 and 2.3026 average.

**Your answer (new numbers):** 3 sentences × 2 spots, 9 words. Scores before [3, 2, 9], after lining up [6, 9]. BOTH RIGHT. You counted 3 × 2 = 6 quizzes yourself. (The target, [3, 2] → [6], follows the same rule; you did not state it and it was not chased.)

**Formal phrasing, mapped word by word:** "The batch and sequence dimensions are flattened so the logits have shape [batch × sequence length, vocabulary size] and the targets have shape [batch × sequence length]."
- batch and sequence dimensions = the sentences and the spots
- flattened = merged into one list of quizzes (3 × 2 = 6)
- logits = the raw scores, [6, 9]
- targets = the right IDs, [6]

The CODE for lining up comes inside the program (Claude writes it, you type it).

---

## 5. Category 4: the four steps in code (IN PROGRESS), the optimizer

**Check:** which optimizer did you use in the MLP and RNN loops? You did not remember the name (you said something like "SDL" or "SLG"). It is **SGD** (S-G-D). You DID remember the shape: made once at the top of the program, with the optimizer step at the bottom of the loop nudging the weights. That is exactly right.

**The rule (taught from scratch, no question inside):**

**new number = old number − (LR × gradient)**, applied to every learnable number at once. LR = learning rate = the nudge size.

| | w | b |
|---|---|---|
| old number | 2 | 0 |
| gradient (from the backward pass) | −24 | −8 |
| LR × gradient (LR 0.05) | 0.05 × −24 = −1.2 | 0.05 × −8 = −0.4 |
| new = old − that | 2 − (−1.2) = **3.2** | 0 − (−0.4) = **0.4** |

- The minus flips negative gradients into an UP nudge. The old guess 6 was below the target 10, so up is right.
- The new guess: 3.2 × 3 + 0.4 = 10.0. That exact hit is lucky for a one-example toy; a real run takes many small nudges.
- For TinyWriter(9,4,3) the optimizer reaches all **295** learnable numbers (two Blocks 214 + TABLE 36 + output layer 45). To be checked against your real output when the file runs.
- Earlier work reappearing: the optimizer finds its numbers through the keeping place (the registry) that nn.Module and nn.ModuleList fill. A plain list of Blocks would hand it 0 numbers.

**For chat:** "The optimizer nudges every learnable number a little, against its gradient."

**Formal phrasing, mapped word by word:** "Stochastic gradient descent updates each parameter by subtracting the learning rate multiplied by its gradient."
- updates each parameter = every learnable number gets changed
- subtracting = old − (...)
- the learning rate multiplied by its gradient = LR × gradient, the 0.05 × −24

**Left open:** the closing question ("which word or line is still foggy?") went unanswered because you stopped exhausted. It is re-posted next stream. Also offered, not yet taught: the other optimizer you will see in transformer code.

---

## 6. Still to do in Step 6 and Step 7

| Item | Status |
|---|---|
| Category 4: optimizer concept | SGD taught; foggy-check open; the other optimizer not taught |
| Category 4: what goes into the loss (nn.CrossEntropyLoss) | concept taught Day 203 (3 laws); the syntax comes with the program |
| Category 4: the program | Claude writes TinyWriter d_model 4 plus the training loop with prints; you type it, run it, send code AND output, explain what happens inside |
| Fix first | `scores = torch.tensor(model(ids, position_list))` → `scores = model(ids, position_list)` |
| Category 5 | run many rounds, read the falling loss |
| Step 7 | generate text one word at a time, decode, check it |

---

## 7. Why today worked

- Your reasoning was right on every concept: shift, one error per spot, teacher forcing, lining up quizzes.
- What slipped was small and mechanical: calculator buttons (Mod vs ÷, flipping the sign), counting spots from 0.
- You decided when to move on ("to save time"), and that was honored. Pace matters in a 365-day series.
- Everything used today was hand-invented toy numbers and calculator arithmetic: all copyright-free.
