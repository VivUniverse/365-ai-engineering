# Day 125 Session Recap — Hyperparameters, Embedding Dimensionality

## What actually happened tonight

You closed a term that's been sitting nameless since Day 122, and got most of the way through a real misconception about what changing that term actually costs you.

## Hyperparameter vs. parameter — CLOSED

Confirmed zero prior exposure to the word. Taught direct:

**Hyperparameter** = a setting YOU choose before training starts, and it never changes during training — never touched by `.backward()` or `.step()`.

**Parameter** = starts random, gets updated by gradient descent every epoch.

Anchored to real code you've already written:
- `nn.Linear(3, 4)` — the `3` and `4` → hyperparameters
- `nn.Conv2d(kernel_size=2, stride=1, padding=0)` — every one of those → hyperparameters
- `lr=0.01`, `epochs=5` → hyperparameters
- The actual numbers *inside* `layer.weight` → parameters (random-initialized, then trained)

You applied this unaided and correctly to `out_channels=3` in `nn.Conv2d`, with accurate reasoning: "manually set, remains static, unchanged by what happens inside the loop."

## Embedding vector size vs. values — CLOSED

Applied the hyperparameter/parameter split to the Day 122 deferred question. First pass, you merged both the SIZE and the VALUES of an embedding vector into "hyperparameter" — one correction needed:

- **SIZE** (3 numbers vs. 300 numbers per word) — hyperparameter. You choose it once, up front, same category as `out_channels`.
- **VALUES** inside the vector (the actual numbers like `[0.42, -1.7, 0.05]`) — parameter. Random-initialized, then trained by the exact same gradient update rule as every other weight you've built.

You correctly confirmed unaided that the values are auto-generated, not hand-typed — same mechanism as `torch.rand()`.

## New preference you named mid-session

You told me directly: for open conceptual/verbal questions, guessing and predicting doesn't help you the way seeing the direct answer plus the reasoning does — you learn better from answer-first, then a check-question after. This is now standing for verbal/conceptual questions specifically. (Predict-before-running still applies to actual hands-on code exercises — that's a separate rule and it isn't changing.)

## Retrain question — IN PROGRESS, not yet closed

Posed: if you changed embedding size from 3 to 300, would the model need retraining?

Your answer: no retraining needed — old numbers just carry over, it'd just cost more compute. This is a genuine, plausible-sounding wrong answer, not a stall — same category as the Day 124 vocabulary mixup.

We started rebuilding it concretely:
- Old embedding table = a matrix, one row per vocabulary word, each row `size` numbers long
- Toy example: vocab of 4 words, size 3 → 4 rows × 3 numbers = **12 real trained numbers**
- New table needs: 4 rows × 300 numbers = **1,200 numbers**

The question left open at the pause: **with only 12 real trained numbers, where would the other 1,188 come from?**

You have NOT yet answered this. It's the very first thing to pick up next session.

## Also confirmed

You asked directly whether any of this (hyperparameters, embedding size) was actually related to RNNs, the stated topic of the stream — good instinct to check rather than silently wonder. Confirmed: yes, directly. `nn.Embedding` is an actual PyTorch layer you'll use inside the RNN/LSTM work coming up. None of tonight was a detour.

## Why you stopped

Exam tomorrow. Legitimate, non-fatigue reason, respected immediately — no pushback given, none needed.

## Still fully conceptual

No RNN/LSTM code has been written across Sessions 17, 18, 19, or 20. All four sessions have been concept-only so far.

## Next session opens with

1. Quick recap of tonight (hyperparameter/parameter, embedding size-vs-values, the retrain question in progress)
2. **Immediate first question:** finish the retrain question — where would the other 1,188 values come from? (Answer to land on: changing the SIZE changes the table's SHAPE — the old trained matrix literally cannot fit into a differently-shaped new one, so that layer has to be reinitialized and retrained from scratch.)
3. Finally close the Day 122 concrete example (why two embedding vectors might end up similar for a non-meaning reason) — paused across **four sessions** now (122, 123, 124, 125)
4. The actual RNN recurrence formula/equation (still 100% untaught — everything so far has been scaffolding: hidden state, embeddings, classification output shape, hyperparameters)
5. `nn.Embedding` and `nn.RNN` syntax — confirm zero prior exposure before showing
6. Vanishing gradients as the motivating problem, then LSTM gates
