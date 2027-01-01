# Day 127 — Session Notes

## Recurrence Formula: FULLY REBUILT FROM ZERO — CLOSED

`h_t = tanh(W_xh · x_t + W_hh · h_(t-1) + b)`

Per his explicit Day 126 request, the entire formula was re-taught from absolute zero — including `tanh`, even though it had closed solidly the session before. Nothing was assumed retained.

**What actually landed for him:** the plain-language version, not the symbol soup —

> **new memory = squash(transformed current input + transformed old memory + nudge)**

Symbol-by-symbol breakdown given (names + pronunciation, since he asked directly):
- `h_t` ("H sub T") — hidden state at the current time step
- `h_(t-1)` ("H sub T minus one") — hidden state at the previous time step
- `x_t` ("X sub T") — input at the current time step
- `W_xh` ("W sub X-H") — weight matrix transforming the current input
- `W_hh` ("W sub H-H") — weight matrix transforming the previous hidden state
- `b` ("B") — bias, same role as in any other network
- `tanh` ("tanch") — hyperbolic tangent, the squashing function

He confirmed, in his own words, what "transformed," "nudge," and "squashed" each mean — all correct, unaided.

---

## Vanishing Gradient Problem: FULLY SELF-DERIVED — CLOSED

Built via guided hand-tracing, no answer handed over at any point. Full chain, in order:

1. tanh caps the **value** to -1..1 — this stops true explosion, confirmed correctly (after one self-caught overstatement: "cannot be zero" → corrected to "cannot go below -1 or above 1").
2. Value-capping ≠ gradient-capping — these are different things. Near the edges of tanh's curve, the **gradient** (slope) shrinks toward zero, even though the value is capped.
3. Repeated multiplication by a fraction less than 1 shrinks fast — verified by hand: `0.3 → 0.09 → 0.027 → 0.0081`. **Flagged as a genuinely new math fact** — he didn't previously know that multiplying by numbers less than 1 repeatedly produces a shrinking (not growing) result.
4. A gradient traveling backward through time has to pass through this shrinking multiplication once per time step.
5. Longer sequences = more time steps = more multiplications = more shrinkage. Confirmed directly: a 3-word sentence multiplies 3 times; a 20-word sentence multiplies 20 times, producing much more shrinkage.
6. A near-zero gradient means `new_weight ≈ old_weight` — the weight barely updates. Confirmed directly: "it does not [change]."
7. This is why RNNs struggle to learn **long-range dependencies** — information from early words fails to update the weights by the time the network reaches later words.
8. This is exactly the problem LSTMs were invented to solve — he now has the "why" before ever seeing the "what."

**Status: CLOSED, confirmed understood.** No re-teach needed next session — reference directly when LSTMs are introduced.

---

## `nn.Embedding`: Introduced

Confirmed **zero prior exposure** to both `nn.Embedding` and `nn.RNN` before teaching began.

Taught as a lookup table: each row = one vocabulary word, each row's contents = that word's embedding vector. Starts as random numbers, updated via the same gradient descent process as any other trained weight.

Comprehension check passed unaided: vocab size 500 × embedding_dim 16 = **8,000 total trainable numbers**.

Syntax shown:
```python
embedding_layer = nn.Embedding(num_embeddings=10, embedding_dim=4)
vector = embedding_layer(word_index)
```

---

## Hands-On Exercise: IN PROGRESS (not yet closed)

**File:** `RNN_Practice_One.py` — first code file of the RNN arc.

**Task:** vocab_size=10, embedding_dim=4, look up index 3, print the vector's shape and the vector itself.

**Bug 1 — RESOLVED, self-fixed.** Used out-of-range index `23` against a 10-row table (valid range 0–9). Correctly traced: table has 10 rows (`num_embeddings=10`), valid indices are 0 through 9, 23 is out of range. Fixed by changing the index to a valid value.

**Bug 2 — NOT YET RESOLVED.** Current code:
```python
word_index = torch.tensor([5])
vector = embedding_layer(word_index)

for epoch in vector:
    print(vector[3])
```
Error: `IndexError: index 3 is out of bounds for dimension 0 with size 1`

Confirmed real shape via his own run: `torch.Size([1, 4])`.

**Reasoning stopped mid-trace** at: what does the `1` in `[1, 4]` actually represent, and why does trying to index dimension 0 at position 3 fail when that dimension only has size 1? He has not yet answered this. He also has not yet re-examined what the `for epoch in vector:` loop is actually doing against the real `[1, 4]` shape — his current description of it ("iterates over rows and columns") is vague and unverified against the real tensor.

---

## Session End

Ended for genuine, directly-stated exhaustion. Respected immediately, no pushback — consistent with standing practice.

## Resume Point (Next Session)

1. Quick recap of this session (per standing session-opener rule).
2. Finish the `vector[3]` trace — get his own explanation of what the `1` in shape `[1, 4]` represents, and why dim-0 indexing beyond size 1 fails.
3. Revisit the `for epoch in vector:` loop itself against the real `[1, 4]` shape.
4. Continue `nn.Embedding` practice as needed.
5. Move to `nn.RNN` syntax — confirmed zero prior exposure — full direct-explanation-first treatment.
6. Vanishing gradients is CLOSED — no re-teach needed, reference directly when LSTMs come up.
