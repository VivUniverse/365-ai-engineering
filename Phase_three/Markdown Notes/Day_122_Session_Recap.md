# Day 122 Session Recap — RNNs/LSTMs Introduction (Part 1)

## Status: IN PROGRESS — paused for exam prep (legitimate, non-fatigue stop)

## What We Covered

### 1. Confirmed zero prior exposure
Confirmed no prior exposure to RNNs, LSTMs, or sequence models of any kind. Starting from a completely blank page.

### 2. The core problem RNNs solve — self-derived
Compared CNNs (images) vs. sequences (sentences):
- Scrambling an image's pixels destroys it (self-derived).
- Scrambling a sentence's word order destroys its meaning (self-derived).
- **Key distinction landed:** an image patch mostly means what it means on its own; a word like "sat" is meaningless in isolation and only gets its actual meaning from the words that came BEFORE it (self-derived, correctly).
- **Core RNN motivation, stated plainly:** a model that processes a sequence one piece at a time, in order, carrying forward memory of everything already seen, so later items can be interpreted using earlier context.

### 3. Hidden state — self-derived analogy, then formalized
- Asked whether a model needs to store every past word literally, or something more compressed.
- **Self-derived, unprompted:** described his own reading experience as having "a general sense" of a sentence rather than remembering every word — this IS the hidden state concept, arrived at independently before the term was given.
- Term **"hidden state"** then formally introduced: a fixed-size vector, updated (not replaced) at every time step, combining (current input + previous hidden state) → new hidden state.
- Walked through the step-by-step mechanism using `"The cat sat on the mat"` — at time step 4, the two ingredients are the current word's embedding vector and the hidden state carried from step 3.

### 4. "Does the model actually understand anything?" — resolved
Real question raised: how can numbers represent "a general sense of meaning" — isn't that just magic?
- Resolved by connecting to a concept already known cold: **weights**. A weight isn't smart — it just ends up at a useful number through training.
- **Correctly reasoned, unprompted:** the hidden state is the same — not understanding, just numbers that end up useful because of training. No comprehension, purely mechanical.

### 5. Weights vs. hidden state — critical distinction, now internalized
- Initially conflated "the weights got tuned to useful numbers" with "so the hidden state must still hold information after a reset."
- Corrected via explicit walkthrough: **weights are permanent** (tuned slowly across all training, fixed after training) vs. **hidden state is temporary** (a scratchpad rebuilt fresh for every new sentence, wiped after processing).
- Confirmed understanding: if the hidden state got reset to zero mid-sentence, the record of that SPECIFIC sentence's earlier words is genuinely gone — but the trained weights (the general skill) are untouched.

### 6. Embeddings — introduced from scratch (new sub-topic, brand new)
Confirmed zero prior exposure to the term "embedding." Built the concept fully from scratch:

- **The core problem:** a model can only do math on numbers, not raw words/characters. Something has to convert a word into numbers before any RNN math can run.
- **The naive/broken approach, examined and correctly rejected:** assign every word an arbitrary ID number (e.g., "cat"=2, "sat"=3, "dog"=47).
  - **Self-identified problem, unprompted:** the numeric closeness of IDs (2 vs 3 vs 47) is arbitrary and has nothing to do with actual meaning — "cat" and "dog" (similar in meaning) could end up numerically far apart, while "cat" and "sat" (unrelated) could end up numerically close, purely by accident of ID assignment order.
- **The real solution — embeddings:** every word gets its own VECTOR (a list of several numbers, not one arbitrary ID), and those numbers are LEARNED during training — the same way weights are learned — so that words used in similar contexts end up with numerically similar vectors.
- **Full mechanism walked through concretely:**
  1. Each word still gets one arbitrary index — but ONLY as a lookup key into a table, carrying zero meaning itself (correctly distinguished from the vector it points to).
  2. That index looks up one row in a big embedding table. At the start of training, every row is filled with random numbers (exactly like randomly-initialized weights).
  3. Gradients flow backward during training and nudge each word's vector toward values that help the model predict correctly. Words used in similar contexts get pulled toward similar vectors over many training examples.
- **Concrete numeric example given** (toy 5-word vocab, 3-number vectors) to make the "it's just a table, word = row lookup" idea fully tangible.
- **Training signal for embeddings — resolved:** the classic task is predicting a word from its surrounding context (e.g., "The ___ chased the mouse"). Words that show up in similar surrounding contexts across many examples get pushed toward similar vectors — not because the model "concludes" anything, but because doing so reduces the loss, same blind gradient-descent process as any other weight.
- **Update mechanism for embedding numbers — explicitly confirmed as NOT a new formula.** Same gradient + learning rate update rule already used in `MLP_from_scratch.py`. No special-case math for embeddings — they're just another set of numbers in the computation graph.

### 7. Where we paused
Mid-explanation, walking through a concrete 5-word/3-number embedding table example, when asked to reason about WHY two words' vectors might end up numerically similar for a "boring," non-meaning-related reason (the actual mechanical answer, not yet given — reserved for next session).

**Open question explicitly deferred to next session (his own, held onto instead of trying to push through fatigue):** "How do we select the SIZE (the 3 numbers, or however many) for the embedding vector — is it random?" — Answer: the vector's LENGTH (dimensionality) is a design choice made in advance (a hyperparameter, like `out_channels` in CNNs), NOT something trained. The dimensionality is fixed by the person building the model before training starts; only the VALUES inside that fixed-length vector are what get learned/randomized-then-trained. This distinction (chosen size vs. learned values) has NOT yet been taught — reserve for next session's opening.

## Session ended for a legitimate, non-fatigue reason
Upcoming exam this Thursday — stopped cleanly to prioritize exam prep. No pushback given, per standing rule.

## Full RNN/LSTM topic list status
- ✅ Core sequence-processing problem (why order + memory matter) — CLOSED
- ✅ Hidden state concept — CLOSED
- ✅ Weights vs. hidden state distinction (permanent vs. temporary) — CLOSED
- 🔨 Embeddings — IN PROGRESS (mechanism, training signal, and update rule all closed; dimensionality-as-hyperparameter question raised but NOT yet answered)
- ⬜ Not yet reached: the actual RNN recurrence formula/equation, `nn.RNN`/`nn.Embedding` syntax, vanishing gradients, why LSTMs exist, LSTM gates, any code at all for this topic

## Resume point (next session)
1. Quick recap of the above (embeddings + hidden state chain).
2. Open with the deferred question: **embedding vector dimensionality is a hyperparameter chosen in advance, not something learned** — teach this distinction explicitly before going further, since he asked "is it random?" and the honest answer is "the SIZE is a design choice, the VALUES inside are what's random-then-trained."
3. Finish the "why do two words end up with similar vectors" concrete walkthrough (was mid-explanation when session ended).
4. Then move to the actual RNN math itself: the recurrence formula, `nn.Embedding` + `nn.RNN` syntax (confirm zero prior exposure before showing, per standing rule), and eventually vanishing gradients as the motivation for LSTMs.
