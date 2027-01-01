# Day 123 Session Recap — Embeddings Rebuild + Classification Output Shape

**Status:** IN PROGRESS (paused for exam prep — legitimate, non-fatigue stop)
**Topic:** RNNs/LSTMs, continuing Session 17's embeddings sub-topic

---

## What Happened This Session

This session was a **rebuild**, not new ground — Day 122 taught embeddings once, but it hadn't fully landed. Flagged honestly at the start rather than pushing forward on shaky footing, so we went back to bedrock, slower, with real-world anchors.

### 1. Why a word becomes a LIST of numbers, not one number
- Rebuilt using the naive "just assign ID numbers" rejection from Day 122 as the starting point.
- **Real-world anchor introduced:** movies rated on 3 independent scales (action / romance / funny), e.g. action movie = `[9,1,2]`, rom-com = `[1,8,6]`. Distance between vectors = similarity. A single ID number can't carry this — the gap between "1" and "2" is arbitrary and meaningless, but the gap between two rating-vectors is meaningful.
- This directly maps onto why embeddings are vectors, not scalars.

### 2. How the model knows what numbers to put in a word's row
- Rebuilt from bedrock: **nothing "knows" anything on purpose.** All vectors start as pure random noise.
- **Extended movie anchor:** predicting whether someone likes Movie X based on liked Movies A/B/C, starting from random guesses, nudging via wrong predictions — same idea as embeddings, applied to words instead of movies.
- Connected explicitly to gradient descent being the **same update rule** already known from MLP/CNN work — not a special case for embeddings.

### 3. Where the "target" comes from (context-prediction task)
- Real question raised: does gradient descent need a target value to know which direction to nudge? **Yes.**
- Correctly self-recalled from his own MLP/CNN training loops: `prediction − target → loss → gradient descent nudges weights`. Applied this directly to embeddings without being told.
- **Key insight taught:** the sentence itself provides the target for free. Hide a real word (e.g. `"The cat ___ on the mat"` → target = `"sat"`), no human labeling required. This is why embedding training scales to billions of sentences with zero manual labeling.

### 4. The deeper snag — "shouldn't the model see all random numbers as equal?"
This was the real conceptual crux of the session, not a stall. Excellent question, taken seriously and traced by hand.

- Separated two conflated ideas: (1) what the target is [already understood], vs (2) how similarity between DIFFERENT words' vectors ever emerges from a symmetric random start [the actual open question].
- **Hand-traced one real training step** on the toy vocab `cat, dog, sat, mat, the` and sentence `"The cat sat on the mat"` (hidden word: `"sat"`).
- Correctly identified, self-derived: **`"dog"` is not touched this round** because it doesn't appear in the sentence — only vectors actually used to produce a prediction get nudged.
- One correction needed: initially said `"sat"` (the hidden/target word) was "used to make the prediction" — corrected to identify that `the, cat, on, mat` (the VISIBLE words) are the actual inputs; the target is never an input, since the whole point is the model never sees it.
- **Payoff, self-articulated after rebuild:** cat and dog vectors are never directly compared to each other. Their eventual closeness is a **side effect** of both repeatedly appearing in structurally similar surrounding-word contexts across millions of sentences — thousands of small, locally-blind nudges, not one deliberate comparison.
- Confirmed understanding: correctly re-explained the full chain back (hide word → guess → compare to target) — one very minor imprecision flagged (see below), otherwise solid.

### 5. New thread opened: what does "closer/farther from target" actually mean?
This surfaced from an imprecision in the restated understanding — said the model's guess gets checked as "closer or farther" from the target, which implicitly treats the output as a single continuous number.

- **Redirected to classification output shape**, using his own known MLP/CNN work as the anchor (deliberate choice — this concept was already exercised there, just not in this framing).
- Walked a concrete counterexample: if a 10-class digit classifier output ONE number, would gradient descent have enough information? (`7 − 4 = 3` — does that mean anything actionable?)
- **Key realization, self-derived after being pressure-tested:** categories (digits 0-9 as class labels) have **no inherent order or distance** — proven by his own answer that swapping labels `0-9` for `A-J` wouldn't change the task at all. Digit "8" is not secretly "closer to" 7 than to 2.
- **Conclusion reached but not yet fully assembled:** a single number is the wrong output shape for classification because it forces false ordering onto unordered categories. The fix — one output number PER category (a full score vector, e.g. 10 numbers for 10 digits) — was introduced via the "10 independent volume knobs" anchor.
- **Session paused here**, mid-question: what should the TARGET look like across those 10 slots when the correct answer is digit 7 (high on slot 7, and what elsewhere)? **Not yet answered — this is the resume point.**

---

## Where This Connects Back to RNNs

This whole output-shape detour exists to eventually explain what the **embedding-training prediction itself** actually outputs — not a single guessed word, but a score across the whole vocabulary (same shape logic as the digit classifier). This will directly set up context for the real RNN recurrence formula later, since RNN outputs at each time step follow the same "one score per possible next-word" logic.

---

## Explicitly NOT Yet Answered / Taught (carry forward)
- What the **target vector** should look like across multiple output slots (e.g. one-hot: high on the correct class, zero elsewhere) — question was posed, not yet answered.
- The original Day 122 deferred question: **why the embedding vector's SIZE is a hyperparameter** (like `out_channels` in CNNs), not learned — still not taught, still the required opener before returning to the paused toy example.
- The paused Day 122 concrete example itself (why two vectors might end up numerically similar for a non-meaning-related/boring reason) — still paused, now even further behind since this session's detour took priority to fix a real conceptual gap first.
- The actual RNN recurrence formula/equation — still not taught.
- `nn.Embedding` / `nn.RNN` syntax — still not taught, zero confirmed exposure.
- Vanishing gradients, LSTM gate mechanism — still not taught.

## No Code This Session
100% conceptual, same as Day 122. No files created or modified.

## Session End Reason
Upcoming exam Thursday — legitimate, non-fatigue stop, respected immediately.
