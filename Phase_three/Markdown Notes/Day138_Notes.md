# Day 138 Notes | Session 33 | LSTM Arc, Part 2

**Topic:** Vanishing-gradient recap, then the LSTM cell state (first pass).
**What today was:** conceptual work plus arithmetic by hand. No code was run. Stopped early because of fatigue, which is a legitimate reason to stop.

---

## 1. Recap check: why 0.99 survives and 0.9 doesn't

- A multiplier closer to 1 loses less per step.
- The missing piece in the first answer was **compounding**: every step shrinks whatever is *left* from the step before, so the losses stack.
- What is being lost: the **gradient signal** that reaches the early timesteps.
- The signal does not split into pieces where some survive and some die. The **whole signal** arrives, scaled down by every multiplier it crossed.

## 2. What one "multiplication" is

- One multiplication = **one link between two neighboring timesteps, crossed backward** during backprop.
- All of it happens inside **one** `.backward()` call, not across epochs.
- `torch.randn(1, 4, 6)` has 4 timesteps, so there are **3 links** (4 to 3, 3 to 2, 2 to 1). 100 timesteps would have 99 links.
- You got this right and explained why it is 3 and not 4 (you start at step 4, so no jump is needed to be there).

## 3. The compounding chain (multiplier 0.9, 3 links)

```
Start: 1
After link 1: 1     x 0.9 = 0.9
After link 2: 0.9   x 0.9 = 0.81
After link 3: 0.81  x 0.9 = 0.729
```

- Signal reaching step 1 = **0.729 times** the original (72.9%).
- **The 2.187 slip:** 0.729 x 3 = 2.187. The 3 (the *count* of links) got used a second time as a multiplier. The count only says *how many times* to multiply by 0.9. Once you have done the three multiplications, the 3 is used up.
- **Sanity check that catches it:** a multiplier below 1 can never make the signal bigger. 2.187 is bigger than 1, so it is wrong.

Stress test (multiplier 0.5, 2 links): 1 x 0.5 = 0.5, then 0.5 x 0.5 = **0.25**. Correct.

## 4. Multiplier vs. percentage (a habit to fix)

Percentage = multiplier x 100.

| Multiplier | Percentage |
|---|---|
| 1 | 100% |
| 0.9 | **90%** |
| 0.5 | **50%** |
| 0.25 | **25%** |
| 0.005 | 0.5% |

"0.9%" or "0.5%" would mean 0.009 or 0.005, which is tiny. The chains were right every time. Only the label was off. You wrote "0.9%" and "0.5%" several times, then got "90%" and "25%" right later. Keep watching this one.

## 5. Pacing check (rough estimate, not a promise)

- Roadmap puts Phase 3 in Months 3-5. Day 138 is month 5, so the calendar says Phase 3 should be wrapping up.
- Left in Phase 3: LSTM theory + syntax + training loop, Datasets/DataLoaders (deferred), the whole Transformer block, and Project 3 (transformer from scratch).
- Rough estimate: about 3-5 weeks, so Phase 3 would end around Day 160-175.
- Phases 4-7 lean more on libraries than from-scratch builds, so they may move faster. Whether to compress anything later is your call.

## 6. Cell state: first pass (bank-account anchor)

**First explanation did not land** (too many ideas stacked at once). Rebuilt with one number.

- The RNN has ONE memory, the hidden state `h`, rewritten from scratch every step: `h_t = tanh(W_xh*x_t + W_hh*h_(t-1) + b)`.
- The LSTM adds a second memory, the **cell state `c`** (same size as `h`), running alongside `h`.
- The cell state update is two moves:

```
c_t = c_prev * keep + note
      (1) multiply the old balance by keep
      (2) add the new note
```

Bank anchor, three separate accounts:

```
Account 1:  8.0 x 0.9 + 1.0 =  7.2 + 1.0 =  8.2
Account 2:  2.0 x 0.9 + 0.0 =  1.8 + 0.0 =  1.8
Account 3: -3.0 x 0.9 + 0.5 = -2.7 + 0.5 = -2.2
```

- `keep` and `note` are the two **ingredients**. **Multiply** and **add** are the two **moves**.
- `keep` and `note` come from weights (the gates). That is next, not done yet.

**Why "not squashed" matters (intro only):** the RNN pushes old memory through tanh, which forces every number into the range -1 to 1, and the weight matrix mixes the numbers together. The cell state does neither to the old balance.

```
tanh(2.0)  ~  0.96
tanh(8.0)  ~  1.0
tanh(-3.0) ~ -0.995
```

Going backward from `c_t` to `c_(t-1)`, the signal only crosses the `keep` multiplication, which is the 0.9 or 0.99 per link from the loop. The network can learn to push `keep` close to 1.

Formal phrasing (introduced, **not closed yet**): *"The cell state is the LSTM's long-term memory vector, updated additively across timesteps."*
- long-term memory vector = the notebook, a list of numbers (`c`)
- updated additively = the "+ note" move
- across timesteps = it carries from step to step

## 7. What was answered and what is still open

**Answered correctly:** links vs. timesteps (3 not 4), the 0.9 chain, the 0.5 chain, 25%, and which two moves turn 8.0 into 8.2 (multiply by keep, then add the note).

**Left open (you asked for a fresh re-explanation next stream):**
1. Your tanh rule "less than or equal to 1 or greater than -1" has a logic bug. Test 50 against it: 50 passes both halves, so the rule doesn't do its job. It needs to say the output is between -1 and 1.
2. Why does tanh make it hard to remember "the number was 8"? Compare the outputs for 2, 8, and 100 side by side and decide whether 8 and 100 can be told apart afterward.

## 8. Not done today

- Forget gate, input gate, output gate, and one full LSTM step
- Cell state vs. hidden state as a formal, closed concept
- `nn.LSTM` syntax, forward pass, and training loop
- The big syntax batch (the 99-step for loop with 0.5, 0.9, 0.99)
- `LSTMs_practice_one.py` was not touched today

## 9. Next stream

1. Motivating opener, wait for "SENSEII, I'm live!!"
2. Quick recap of Day 138
3. Fresh re-explanation of the tanh-squashing point (your request), then a confirming question
4. Then the forget gate, one idea at a time
