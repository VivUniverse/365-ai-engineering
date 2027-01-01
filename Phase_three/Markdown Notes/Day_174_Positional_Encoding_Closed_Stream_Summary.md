# Day 174 - Positional Encoding CLOSED (Stream Summary)

**Series:** AI Engineering for 365 Days
**Where this sits:** Phase 3 -> Transformer Architecture -> Positional Encoding (Step 6 part C, Step 7 pieces 4 and 5)
**Result:** POSITIONAL ENCODING FULLY CLOSED. You said Day 173 you wanted it finished in one stream, and you did it.
**Stopped:** tired, right as Encoder-Decoder / Cross-Attention was introduced. Honored immediately.

---

## 1. What got CLOSED today

| # | Item | How it closed |
|---|------|---------------|
| 1 | Piece 4 re-teach: `position_list[:, 1::2] = torch.cos(turn_table)` | You said "spots 1, 3, 5, 7" and that you already explained it on stream Day 173. Conceded. |
| 2 | `+` between two tensors (element-wise addition) | Taught from scratch with bank balances. `[3,0,8] + [5,7,2]` -> `8, 7, 10` right. |
| 3 | Piece 5: add the position list to the embeddings, check shapes | Ran the code. Shapes `[2, 8]`, `[2, 8]`, `[2, 8]` matched your prediction. |
| 4 | Step 7, the code, ALL 5 pieces | Closed with piece 5. |
| 5 | Part C word 1: **sinusoidal** | Means "built from sine and cosine." |
| 6 | Part C word 2: **frequency** | Wheel speed. Example: 0.3 vs 0.003 -> 0.3 is the higher frequency. |
| 7 | Part C word 3: **wavelength** | Steps for one full turn = 6.28 / frequency. |
| 8 | Part C last piece: **d_model and the 10,000** | Mapped onto your own code line by line. |
| 9 | Cold check: list shape on a new pair | 8 wheels, 20 words -> `[20, 16]`. Right, with the right reasoning. |

---

## 2. Piece 4 re-teach: the cos line in three parts

```python
position_list[:, 1::2] = torch.cos(turn_table)
```

| Part | Meaning |
|------|---------|
| LEFT `position_list[:, 1::2]` | The slot: every ROW (`:`), COLUMN spots 1, 3, 5, 7 (`1::2`). Shape `[2, 4]`. |
| `=` | Put in. The right side is computed FIRST, then put into the slot. |
| RIGHT `torch.cos(turn_table)` | The SIDEWAYS numbers, shape `[2, 4]`. Fits the `[2, 4]` slot. |

Your real position 1 cos numbers landing in spots 1, 3, 5, 7:

| wheel | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| cos number | 0.5403 | 0.9950 | 0.99995 | 1.0000 |
| spot | 1 | 3 | 5 | 7 |

The sin line is the same idea with `0::2` (spots 0, 2, 4, 6). Together the two lines cover all 16 slots, so no zeros from `torch.zeros` are left.

---

## 3. Piece 5: add the position list to the embeddings

**The hole it fills:** the position list sat alone. Attention can only use position if it is inside the list going INTO W_Q / W_K / W_V, so each word's embedding gets the position list added, spot by spot. Both lists must have the SAME length, which is why `d_model = 2 x wheels = 8` matters.

**Invented example (EXAMPLE only, embedding numbers made up by hand), position 1:**

| spot | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| embedding | 1.0 | 2.0 | -1.0 | 0.5 | 3.0 | 0.0 | -2.0 | 1.5 |
| position list | 0.8415 | 0.5403 | 0.0998 | 0.9950 | 0.0100 | 0.99995 | 0.0010 | 1.0000 |
| sum | 1.8415 | 2.5403 | -0.9002 | 1.4950 | 3.0100 | 0.99995 | -1.9990 | 2.5000 |

### Side question you asked: are the embedding numbers random?

| | where the numbers come from | changes in training? |
|---|---|---|
| embedding (my table) | invented by hand | no, just an example |
| embedding (real model) | random start, then LEARNED | **yes** |
| position list | the sin/cos formula | **no** |

Formal phrasing: "The embeddings are learned parameters, randomly initialized. The sinusoidal positional encoding is fixed and deterministic."

### `+` from scratch (bank accounts)

| spot | 0 | 1 | 2 |
|---|---|---|---|
| balance | 10 | 20 | 30 |
| deposit | 1 | 2 | 3 |
| balance + deposit | 11 | 22 | 33 |

```python
import torch
balance = torch.tensor([10, 20, 30])
deposit = torch.tensor([1, 2, 3])
new_balance = balance + deposit
print(new_balance)   # tensor([11, 22, 33])
```

Formal: "element-wise addition", "same shape in, same shape out."

### Heads-up raised once (done)

The 90/30/10/1 degree wheels were hand-picked toy wheels. In your real 4-wheel run the speeds are 1, 0.1, 0.01, 0.001, so wheel 0 repeats after about 6.28 positions and wheel 2 after about 628. Not whole numbers, so the full list effectively never repeats exactly. The idea (slower wheel = later repeat) is unchanged.

---

## 4. The final code you ran (your version, 4 wheels, 2 positions)

```python
import torch

torch.manual_seed(42)

num_wheels = 4
num_positions = 2

wheels = torch.arange(num_wheels)
ratio = wheels / num_wheels
speed = 1/10000 ** ratio

positions = torch.arange(num_positions).float()
turn_table = torch.outer(positions, speed)

position_list = torch.zeros([num_positions, 2 * num_wheels])

position_list[:, 0::2] = torch.sin(turn_table)
position_list[:, 1::2] = torch.cos(turn_table)

embeddings = torch.randn(num_positions, 2 * num_wheels)
with_position = position_list + embeddings

print(embeddings.shape)
print(position_list.shape)
print(with_position.shape)
print(with_position)
```

**Your real output:**

```
torch.Size([2, 8])
torch.Size([2, 8])
torch.Size([2, 8])
tensor([[ 1.9269,  2.4873,  0.9007, -1.1055,  0.6784, -0.2345, -0.0431, -0.6047],
        [ 0.0893,  2.1890, -0.2926, -0.4086, -0.7179,  0.4405, -0.7678,  1.7624]])
```

Your explanation: the position list adds to the embeddings, and both are `[2, 8]`. That is the real reason it works: same shape means every spot has a partner.

**Position 0 worked out (embedding numbers recovered from your output):**

| spot | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| embedding | 1.9269 | 1.4873 | 0.9007 | -2.1055 | 0.6784 | -1.2345 | -0.0431 | -1.6047 |
| position list | 0 | 1 | 0 | 1 | 0 | 1 | 0 | 1 |
| sum | 1.9269 | 2.4873 | 0.9007 | -1.1055 | 0.6784 | -0.2345 | -0.0431 | -0.6047 |

Free notes (not chased): my pasted file used 3 positions and yours used 2; you wrote `position_list + embeddings` (same result in either order); your terminal line ended in `..._three.py`, so it is unclear which file holds this version.

---

## 5. Part C: the formal names

| your word | formal name | your numbers |
|---|---|---|
| wheel speed | **frequency** | 1, 0.1, 0.01, 0.001 |
| steps for one full turn | **wavelength** = 6.28 / frequency | 6.28, 62.8, 628, 6280 |
| 2 x wheels | **d_model** | 8 |
| `ratio` | **2i / d_model** | 0, 0.25, 0.5, 0.75 |
| 10000 | a design choice | 10,000^0.5 = 100 |
| HEIGHT and SIDEWAYS lists | **sinusoidal positional encoding** | `torch.sin`, `torch.cos` |

Why `2i / d_model` equals your `ratio`: the 2 on top and the 2 in `d_model = 2 x wheels` cancel, leaving wheel / number of wheels.
Written from scratch (nothing from the paper).

**Sinusoidal:** you had looked it up and thought it meant the wavelength. Correction: it just means "built from sine and cosine."

**Frequency check:** wheel A (speed 0.3) vs wheel B (speed 0.003): A is higher. Label note: all wheels are the same size (radius 1), so say "higher frequency" or "bigger speed number," not "bigger wheel."

**Wavelength check:** speed 0.2 -> you set up 6.28 / 0.2 (right) but answered 62.8 after a "scoot the decimal" shortcut that belongs to speed 0.1. The calculator gave **31.4**. Sanity checks: 31.4 x 0.2 = 6.28, and speed 0.2 is double speed 0.1, so half the steps. An arithmetic slip, not a logic problem.

**Wheel-by-wheel chain (your 4-wheel run):**

| wheel | `ratio` | 10,000^ratio | speed = 1 / that |
|---|---|---|---|
| 0 | 0 | 1 | 1 |
| 1 | 0.25 | 10 | 0.1 |
| 2 | 0.5 | 100 | 0.01 |
| 3 | 0.75 | 1,000 | 0.001 |

You got wheel 3's 2 x 3 / 8 = 0.75, then (after the table) saw that `ratio` holds it. Wheel 1: 0.25 in `ratio`, 1 / 10 = 0.1. My "end up with" wording in the wheel 1 question was vague (your "turn table" answer named the NEXT stop in the chain); owned that.

---

## 6. Cold check (new pair, EXAMPLE only)

8 wheels, 20 words -> `position_list` shape `[20, 16]`. Your reasoning: positions are the ROWs, COLUMNs = 2 x wheels. Right. Label note: nothing is "added" to the COLUMNs; the count IS 2 x wheels.

---

## 7. Where you stopped

- **Category reached:** Phase 3 -> Transformer Architecture -> Encoder-Decoder and Cross-Attention (piece 1 of the 3 left before Project 3).
- **The hole it fills:** everything built so far reads ONE sentence. Translation has TWO sentences (the one you read and the one you write), and the word being written must look back at the sentence it is translating. Self-attention alone cannot do that.
- **Your answer:** you have not worked with encoder, decoder or cross-attention, and you need them taught from scratch. Teaching starts next stream.

## 8. Remaining count

**3 pieces before Project 3:**
1. Encoder-decoder and cross-attention (NEXT)
2. Modern improvements: Flash Attention, KV caching, MoE
3. Dataset gap-fill

Then Project 3. Paper reading is off-stream.

## 9. Standing reminders

- **Copyright-free rule:** everything used so far this stream was hand-invented numbers, plain code and self-generated tensors. Nothing from the 2017 paper was shown. Only copyright-free/open material from here on; anything not free to use gets created from scratch.
- **Stream safety:** your pasted terminal output shows your Windows user-folder path again. Run `cls` before going live or crop it. Your call whether it is public.
