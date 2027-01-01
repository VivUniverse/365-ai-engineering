# Day 126 Session Recap — RNNs/LSTMs (Session 21)

## What closed tonight

### 1. Embedding-Resize / Retrain Question — CLOSED
**Question:** If embedding vector size changes from 3 to 300, does the model need retraining?

**Answer (self-derived, in his own words):** No, the numbers can't carry over. The old embedding table is a **grid** — shape (4 words × 3 numbers) = 12 real trained numbers. Changing size to 300 creates a *differently-shaped* grid (4 × 300 = 1,200 numbers needed). The old 12 numbers are genuinely stored — they're not lost — but their positions don't exist in the new shape, so they can't be copied over. The layer gets **reinitialized** (fresh random numbers fill all 1,200 slots) and **retrained from scratch** via gradient descent, same mechanism as any other weight.

**One correction made:** initially said the old numbers "aren't stored anywhere" — corrected to the accurate framing: they ARE stored, they're just shape-incompatible with the new table.

---

### 2. Coincidental Embedding Similarity — CLOSED (deferred since Day 122, closed after 4 sessions)
**Question:** Why might two embedding vectors end up similar for a reason that has nothing to do with real meaning?

**Answer:** Embeddings get pulled together purely by **co-occurrence patterns** in training data — the model has no concept of categories like "color" or "animal." In a small/narrow dataset, two unrelated words can appear next to identical neighboring words every time, so their vectors get pulled close together by accident (toy example used: "blue"/"red"/"green" only ever appearing next to "jerseys"/"Gatorade" in a tiny sports-only dataset). In large, diverse datasets this is much less likely — real semantic similarity (e.g. cat/dog) shows up because the pattern holds across many varied contexts, not just one narrow dataset.

Correctly restated unaided, including the reasoning for why bigger datasets reduce coincidental similarity.

---

### 3. RNN Hidden State Mechanism — CLOSED
**Correction made:** initial description treated the hidden state as a growing archive that stores every word seen so far. **Wrong.**

**Correct mechanism:** the hidden state is a **fixed-size vector** that gets **overwritten** (not appended to) at every time step. Each new hidden state is a blend of the old hidden state + the current input — a single summary, not a growing list. This is also why long sequences can lose early information over time (a preview of the vanishing gradient problem, not yet formally taught).

---

### 4. RNN Recurrence Formula — INTRODUCED, partially closed

```
h_t = tanh(W_xh · x_t + W_hh · h_(t-1) + b)
```

| Symbol | Meaning |
|---|---|
| `h_t` | hidden state right now (this step) |
| `h_(t-1)` | hidden state from the previous step |
| `x_t` | the current input (e.g. current word) |
| `tanh` | activation function — squashes any number into the range -1 to 1 |
| `W_xh` | weight matrix transforming the current input |
| `W_hh` | weight matrix transforming the previous hidden state |
| `b` | bias term |

**`tanh` — CLOSED.** Confirmed prior ReLU exposure but taught fresh per request. Correctly explained: keeps numbers in a stable range so they don't explode or vanish across repeated self-feeding steps.

**`W_xh`, `W_hh`, `b` — explained, not yet self-restated.** Key point taught: these three are the *same* weights reused at every single time step — that's the literal meaning of "recurrent." Session paused for genuine fatigue before getting his own restatement of why that matters.

---

## Standing pattern reminders (unchanged, still active)
- Rebuild-from-bedrock approach worked again tonight (twice) — plausible-wrong answers corrected via concrete shape/context walkthroughs, not by re-explaining louder.
- Direct-answer-first (Day 125 preference) used for the coincidental-similarity concept since it was totally unfamiliar — worked, but needed a second full example before it landed.
- Honest fatigue call respected immediately, no pushback.

## Not yet taught
- Full recurrence formula fluency (`W_xh`/`W_hh`/`b` need re-explaining next time, by his own request)
- `nn.Embedding` / `nn.RNN` syntax
- Vanishing gradients (motivating problem)
- LSTM gates/mechanism
- No RNN/LSTM code written yet across Sessions 17–21 (five sessions, all conceptual)

## Resume point (next session)
1. Quick recap of Day 126
2. **Re-explain the full recurrence formula from scratch**, as explicitly requested — don't assume retention. `tanh` already closed but fine to touch briefly; `W_xh`/`W_hh`/`b` need re-teaching.
3. Get his own restatement of why the same three weights are reused at every time step
4. `nn.Embedding` / `nn.RNN` syntax (confirm zero prior exposure before showing directly)
5. Vanishing gradients as the motivating problem, then LSTM gates
