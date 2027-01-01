# Day 132 Session Recap — RNN Training Loop, Conceptual Scaffolding

## Topic: The RNN Training Loop (sequence-specific mechanics)

### 1. Initial misconception corrected
Opened believing the RNN training loop is identical to the MLP/CNN training loop, since the four steps (forward pass, loss, backward pass, optimizer step) are the same. Corrected: the four *steps* don't change, but two sequence-specific mechanics sit underneath them that MLPs/CNNs never had to deal with.

### 2. Hidden state reset problem — CLOSED
- **Analogy used:** reading a book (memory carries word-to-word via the hidden state) vs. looking at a stack of separate photos (each judged in total isolation, nothing carries over).
- **Concrete example:** two unrelated sentences, "The dog chased the ball." and "Pizza is my favorite food." If the hidden state isn't reset between them, the leftover memory from the dog sentence bleeds into the pizza sentence.
- **Correct restatement (unaided):** "If we never reset the hidden_state the memory will bleed into the new sentence."
- **Formal phrasing mapped on:** `h_0` (hidden state at time step 0) is initialized to zeros at the start of every new sequence. By default, `nn.RNN` auto-zeros `h_0` when no hidden state is explicitly passed in — the real danger isn't PyTorch's default, it's a training loop that accidentally carries the previous sequence's `h_n` forward as the next sequence's `h_0`.

### 3. Per-timestep loss aggregation — CLOSED (flagged as needing repetition to fully solidify)
- **Walkthrough example:** next-word prediction on "The dog chased the ball." — the RNN predicts at every timestep (matches the `output` tensor's per-timestep structure from Day 129), not just once for the whole sequence.
- **Core new idea:** multiple predictions per sequence → multiple individual loss values → these get combined (typically averaged) into ONE number before `.backward()` is called.
- **Mapped onto MLP comparison:** MLP = one example → one prediction → one loss → backward. RNN = one sequence → multiple predictions (one per timestep) → multiple losses → averaged into one number → backward.
- **Formal phrasing mapped on:** loss computed "per timestep," then "aggregated" (usually averaged) across the sequence before backward pass.
- Self-rated: makes sense, but not yet fully solid — expects repetition/real practice to lock it in, which is the right instinct for this kind of concept.

### 4. `optim.SGD` — re-anchored (not new, prior exposure from Sessions 6-10)
- Correctly self-flagged as forgotten from disuse rather than guessing.
- **Re-taught via the "dials" analogy:** backward pass calculates the gradients (which direction/how much each weight — each "dial" — should move); `optim.SGD`/`optimizer.step()` is what actually turns the dials, using the learning rate to control how big each turn is.
- **Confirmed via his own unaided correct answer** to "what happens if you call `.backward()` but never `optimizer.step()`?" → "We would have our gradient value stored in the `.grad`'s attribute, however, the weights would never be nudged since the optimizer step is in charge to nudge the weights to have a lesser error." Fully correct, traced the real mechanism.
- **Formal phrasing mapped on:** "Stochastic" = updating based on a batch/subset of examples rather than the whole dataset each step (a bit noisy/random, hence "stochastic"). "Gradient Descent" = moving weights in the opposite direction of the gradient, to go downhill on the loss.

## Not yet reached
- `nn.CrossEntropyLoss()` / `nn.MSELoss()` — question posed (prior exposure or brand new?) but not yet answered before the session ended.
- No actual RNN training loop code written yet this session — 100% conceptual, continuing directly from Day 131's code work.

## Session end
Paused for genuine, directly-stated fatigue. Respected immediately, no pushback — real ground was covered today (two closed concepts plus a solid re-anchor), and the session ended cleanly rather than pushing through.

## Resume point (next session)
1. Quick recap of Day 132 (hidden state reset, per-timestep loss aggregation, SGD re-anchor).
2. Confirm `nn.CrossEntropyLoss()` / `nn.MSELoss()` — ask first, teach fully if new.
3. Continue building the actual RNN training loop syntax (forward → loss → backward → optimizer, sequence-aware, with the hidden-state-reset rule now built in) in a new practice file.
4. LSTM gates remain the eventual capstone of this arc — vanishing gradients (Day 127) and grad_fn (Day 128) are both already closed and can be referenced directly, no re-teach needed.
