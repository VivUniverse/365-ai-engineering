# Day 131 Session Recap — RNNs (Session 26)

## What we closed today

### 1. `input_size` / `hidden_size` re-anchor — CLOSED
Opened with a light re-anchor check (per the standing rule) since fatigue cut Day 130's session before this got confirmed.

- First answer conflated `input_size` with **sequence length** — a plausible-sounding wrong reasoning chain, not a random guess.
- Traced it back yourself through your own already-closed `(5, 6, 4)` batch_first shape: correctly identified that `input_size` must be one of the three numbers already named, and landed on **features (4)** — the count of numbers representing ONE word at ONE time step.
- Confirmed with a follow-up: if embedding_dim changed from 4 → 8, `input_size` becomes 8, "because now 8 numbers represent one word." Correct reasoning, not just the right number.

**Final locked understanding:**
- `input_size` = numbers received per time step = tied to embedding_dim = **fixed by the data**
- `hidden_size` = size of internal memory = **your choice**, a hyperparameter

### 2. First real 3D `nn.RNN` forward pass — CLOSED
New file: `RNN_Practice_four.py`. Built independently — you asked for the algorithm steps only, no syntax handed over, and wrote the code yourself.

**Bugs hit and self-diagnosed (not handed the fix):**
1. Initially fed the leftover single-word `vector` from an earlier exercise into the RNN instead of your actual `(5,6,4)` practice tensor — caught by rereading your own file.
2. Real shape-mismatch error: `RuntimeError: input.size(-1) must be equal to input_size. Expected 5, got 4`. Traced it back to the actual error message yourself, correctly identified `input_size=5` (from your `nn.Embedding` line) as the number that didn't belong, and fixed it by reshaping your tensor to `(5, 6, 5)` to match.

**Prediction step (done properly, before running):**
- First guess was wrong on both counts — `output` reused `input_size` (5) instead of `hidden_size` (8), and `h_n` was given as `(1, 8)`, missing the batch dimension entirely.
- Corrected through guided questions, not told directly:
  - `output` → **(5, 6, 8)** — batch, sequence length, hidden_size (the RNN outputs a hidden state per time step, not the raw input)
  - `h_n` → **(1, 5, 8)** — num_layers, batch, hidden_size (one final hidden state PER sentence, not one shared across the batch)

**Real output ran and matched both predicted shapes exactly.**

This is the first time you've run `nn.RNN` on real 3D batch/sequence data — previously only ever run on a 2D single-word case (Day 129).

## Session end
Paused for genuine hunger — a real, non-emergency reason, respected immediately with no pushback. You were offered a fork (push toward the training loop vs. consolidate/practice more shape variations first) and chose to end here.

## Resume point — next session
1. Quick recap of Day 131 (standing rule).
2. Decide on and begin the full **RNN training loop** on sequence data — forward pass, loss, backward pass, optimizer step — applied specifically to sequence/hidden-state mechanics. This is new territory distinct from the MLP/CNN training loops already closed. Not yet started.
3. LSTM gate mechanism remains the eventual capstone of this arc. Both prerequisites are already fully closed and ready to reference directly: vanishing gradients (Day 127) and grad_fn/autograd (Day 128).

## What's confirmed fully known now
Everything through Day 130, **plus**: `input_size` fully closed via self-traced re-derivation (not just re-stated), and a full real 3D `nn.RNN` forward pass — both `output` and `h_n` shapes correctly predicted and code-verified on genuine batch/sequence data.

## Not yet taught/closed
The RNN training loop (forward/loss/backward/optimizer on sequence data), full general fluency reading/predicting arbitrary tensor shapes from PyTorch output, LSTM gates/mechanism, anything Transformer-related, DataLoader/multi-sample training mechanics.
