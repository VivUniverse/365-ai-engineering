# Day 128 — Session 23 Notes
## AI Engineering for 365 Days — Phase 3 (RNNs)

### 1. Embedding Shape Bug — CLOSED
Picked up mid-bug from Day 127: `IndexError: index 3 is out of bounds for dimension 0 with size 1` on `vector[3]`.

- Root cause: conflated **the embedding table** (10 rows — the full vocab) with **`vector`**, the *output* of looking up one word (1 row).
- Rebuilt from bedrock: "the table is the entire vocabulary the model has access to; the vector is one specific word from that vocabulary that we asked for, not the entire thing."
- Stress-tested with a 2-word lookup (`torch.tensor([5, 7])`) — after one more wrong guess, correctly derived: 2 values in → 2 rows out, 4 columns per row (fixed, from `embedding_dim`), correct nested-bracket structure (`[[...],[...]]`) built unaided.
- Fixed code, run for real:
  ```
  torch.Size([1, 4])
  tensor([[ 0.4222, -0.9002,  1.9950, -1.9226]], grad_fn=<EmbeddingBackward0>)
  ```
  Predicted shape/structure matched exactly. Predicted value range (-1 to 1) didn't match — correctly explained as untrained random initialization, not tanh-bounded.

### 2. `grad_fn` — Taught from zero, CLOSED
- Confirmed no prior exposure.
- Built directly from his own backprop/vanishing-gradient knowledge: any tensor produced by an operation on **trainable weights** gets tagged with the operation that created it, so autograd knows how to compute its gradient later during the backward pass.
- One correction: initially said it tracks "any" forward operation — narrowed to specifically operations on trainable weights (plain tensors like `word_index` have no `grad_fn`).
- Formal phrasing mapped on and confirmed landed.

### 3. `nn.RNN` — Introduced (confirmed zero prior exposure)
- Framed as: the recurrence formula (already closed Day 127) applied automatically across every time step in a sequence, feeding each hidden state forward into the next step.
- `input_size` — matches `embedding_dim`, how many numbers arrive per time step.
- `hidden_size` — a **chosen hyperparameter**, not computed by PyTorch. One conflation corrected (value of `h_t` vs. size of `h_t`), resolved via direct parallel to `embedding_dim`. Final correct restatement in his own words: *"hidden_size sets the slots of the hidden state, not the actual values themselves."*
- Layer built and printed successfully in `RNN_Practice_Two.py`:
  ```python
  rnn_layer = nn.RNN(input_size=4, hidden_size=8, batch_first=True)
  print(rnn_layer)
  # RNN(4, 8, batch_first=True)
  ```
- `batch_first` explicitly deferred — will be covered once real shapes are on screen.

### Minor flag (not fixed, not blocking)
`print(vector.size)` — missing parentheses — printed the method object instead of the shape. Use `.shape` or `.size()`. Fix next time it's touched.

### Session end
Ended on a direct, honest fatigue call — respected immediately.

### Resume point — Session 24
1. Quick recap of Day 128.
2. Run an actual **forward pass** through the `nn.RNN` layer just built — feed the embedding output through it, predict output shape first.
3. Understand `batch_first` concretely once real shapes are visible.
4. Continue toward a full RNN training loop on sequence data.
5. LSTM gate mechanism remains the eventual capstone — vanishing gradients (Day 127) and `grad_fn`/autograd (Day 128) are both CLOSED, reference directly, no re-teach needed.
