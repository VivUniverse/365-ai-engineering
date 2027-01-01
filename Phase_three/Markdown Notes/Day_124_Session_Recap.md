# Day 124 — Session Recap
## Classification Output Shape — CLOSED. One-Hot Encoding Landed.

### What happened this session

Picked up exactly where Day 123 left off: mid-question on what the TARGET should look like across multiple output slots in a classification problem.

### The core answer, derived (with real struggle, fully resolved)

**One-hot encoding.** For a category problem with N possible classes, the target is a list of N numbers — a single **1** at the index of the correct class, and **0** everywhere else.

Example locked in: digit classifier, correct answer = 2 →
`[0,0,1,0,0,0,0,0,0,0]`

You reproduced this correctly, unaided, on a fresh example (digit 2) after being shown the digit-7 case directly — real transfer, not just repetition.

### The real struggle points (documented honestly, not smoothed over)

- Initially conflated "the target IS the digit 7" with "the target vector contains scores per slot" — needed the digit-to-digit swapped several times before "high knob / low knob" language clicked.
- Once "high/low" landed verbally, briefly reverted to writing the digit's own value (7) into the slot instead of a placeholder score — needed the direct answer (1 for correct, 0 for wrong) given outright after a few unproductive cycles, per the standing "2-3 exchanges without landing → teach directly" rule.
- Explicitly said the reading-only approach wasn't working. Flagged directly, not avoided — respected in the moment, teaching continued with more direct exposition rather than a full method change.

### Real misconception surfaced and corrected: model "vocabulary"

You assumed the model only ever knows the ONE sentence it's currently being trained on ("The cat sat on the mat" = 6 words), with no broader knowledge — reasoning that unlike a human, a model "doesn't know anything unless it's been trained."

**That instinct (models only know what they were trained on) was actually correct** — but the assumption that training = one sentence in isolation was not. Corrected: real models are trained on millions/billions of **example sentences**, and the **vocabulary** is the set of all *distinct* words seen across that entire pile — typically tens of thousands of unique words, even though the training text itself is far larger (repeats don't add new vocabulary entries).

You correctly distinguished, after one redirect: **number of training examples** (huge, millions+) vs. **vocabulary size** (distinct words only, tens of thousands) — these are NOT the same number, and conflating them was the direct cause of the next stumble.

### Connected back to context-prediction (the reason this detour opened)

Applied the classifier rule (`output slots = number of possible categories`) to context-prediction:
- Categories = the vocabulary (tens of thousands of words)
- Therefore: tens of thousands of output slots, one per vocabulary word
- Target = one-hot vector across that whole vocabulary (1 on the correct word, 0 everywhere else)

Formal phrasing given and mapped back onto the concrete build: **"the output layer produces a probability distribution over the vocabulary."**
- "over the vocabulary" = one slot per word in the derived tens-of-thousands set
- "distribution" = the values spread across every one of those slots
- "probability" = unlike the hard one-hot TARGET, the model's actual PREDICTION gives each word a confidence score between 0 and 1, all summing to 1 — not a clean 0/1 itself

Self-assessed honestly at the end: has the **gist**, not full fluency yet — correctly identified this needs repetition to solidify, which is the accurate and expected state for a brand-new topic on first exposure.

### Session ended

Legitimate, non-fatigue stop: exam in 2 days. Respected immediately, no pushback — per standing rule, a direct honest "I need to stop, real reason X" is never treated as a skip attempt.

### Zero-assumption check posed but NOT YET ANSWERED (next session opener)

Asked whether "hyperparameter" is already a known term before using it to explain embedding vector size — **not yet answered, ask again fresh at the top of next session, do not assume the answer either way.**

---

**No RNN/LSTM code has been written yet — Sessions 17, 18, and this session (19) have all been 100% conceptual.**
