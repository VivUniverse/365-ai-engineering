# Day 133 Session Recap — RNN Training Loop, Continued (Loss Functions)

**Status:** 100% conceptual session — no code written. Continuing directly from Day 132's resume point.

---

## What Was Covered

### 1. `nn.MSELoss()` (Mean Squared Error) — CLOSED
- For **regression** — predicting a continuous number, not a class.
- Mechanism taught via a temperature-prediction example (predicted 68.5°, actual 72°):
  1. **Error** — subtract (72 - 68.5 = 3.5)
  2. **Squared** — 3.5² = 12.25
  3. **Mean** — average across all predictions
- Why squaring: makes all errors positive (so over- and under-estimates don't cancel out when averaged), and punishes large errors disproportionately harder than small ones.

### 2. `nn.CrossEntropyLoss()` — introduced, softmax and log taught as prerequisites, full mechanism CLOSED
This took three sub-concepts, each confirmed as brand new before teaching:

**Softmax — CLOSED (took two passes)**
- First pass (raw logits → exponentiate → divide by sum) didn't fully land — the exponentiation step "slipped."
- Rebuilt via a real-world anchor: three friends (Cat, Dog, Ran) reporting hunger scores as pizza-slice "votes."
- Landed on: **exponentiating is a "confidence amplifier"** — it doesn't just make every score positive, it specifically stretches the gap so a small lead in raw score becomes a much bigger lead in final share (e.g. a 1.9-point raw gap became a 6.7x gap after exponentiating). Dividing by the total afterward just rescales into real percentages that sum to 1.
- Confirmed understood on the second pass.

**Log (natural log) — CLOSED**
- Confirmed brand new (no prior exposure to "log probability" or "negative log likelihood" in any context).
- Core property taught: `log` of a number close to 1 is close to 0; `log` of a number close to 0 is a large negative number — punishment escalates sharply, not proportionally, as confidence drops.
- One trace-back moment: he initially reasoned `-log(0.10)=2.30` from the *gap to 100%* (90% vs. 80%) rather than from what log actually computes — corrected by explicitly defining `log(x)` as "e raised to what power gives x," with `e^(-2.30) ≈ 0.10` as the concrete check. Landed as: "not something you compute by hand normally — like square roots, it comes from a calculator/`math.log()`, but the *shape* of the pattern (closer to 1 → closer to 0; closer to 0 → huge negative) is what to hold onto."

**Full CrossEntropyLoss pipeline — CLOSED**
- Full chain taught end-to-end: raw logits → softmax (probabilities) → take the correct class's probability → negative log of that → that's the loss.
- `loss = -log(confidence in correct class)` — worked with real numbers (0.66 confidence → loss ≈ 0.42; 0.99 confidence → loss ≈ 0.01; 0.01 confidence → loss ≈ 4.6).
- `nn.CrossEntropyLoss()` in PyTorch does the entire pipeline (softmax included) in one call — noted explicitly, not yet touched in code.

### Not yet fully closed
- A comprehension check ("why does 10% confidence get punished more than double as hard as 20% confidence") was posed and is **mid-trace** — first answer reasoned from the wrong basis (gap-to-100%), was corrected back to the actual log mechanism (`-log(0.10)≈2.30` vs. `-log(0.20)≈1.61`, and 2.30 is *not* more than double 1.61 — so the "gets punished more than double" framing in the question itself was about to be walked through when the session paused). **This comprehension check is unresolved — pick it back up at the start of next session before moving to code.**

---

## Session ended
Genuine, directly-stated fatigue — respected immediately, no pushback.

## Not yet taught/closed (carried forward)
- The exact resolution of the "10% vs 20% confidence punishment" comprehension check (paused mid-trace)
- The actual RNN training loop CODE — forward pass, loss, backward pass, optimizer step, hidden-state-reset applied — no code written yet across Sessions 27 or 28
- Full general fluency reading/predicting arbitrary tensor shapes from PyTorch output
- LSTM gates/mechanism
- Anything Transformer-related
- Training loops on real multi-sample datasets/DataLoader mechanics
