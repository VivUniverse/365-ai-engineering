# Day 154: Self-Attention, The Dot Product (Where RAW SCORES Come From)

**Category path:** Phase 3 → The Transformer Architecture → Self-Attention
**Session end:** honest stop (tired). Not a conceptual gap.
**Stream title used:** Self-Attention: The Dot Product (Day 154/365) | AI Engineering for 365 Days [Horizontal Stream]

---

## 1. What we worked on today

### Step 1 of 3 in Self-Attention: the dot product. CLOSED.

**The hole it fills:** the RAW SCORES 6, 4, 2 had been handed to you in earlier sessions. Today you produced them yourself.

**The rule, from scratch:** multiply the matching spots of two lists, then add everything up.

| spot | P | Q | P × Q |
|---|---|---|---|
| 1st | 2 | 4 | 8 |
| 2nd | 0 | 5 | 0 |
| 3rd | 3 | 1 | 3 |

Total = 11. That is the dot product, the kind of number we call a **RAW SCORE**.

**Why it measures "related":** a spot only adds a lot when BOTH lists have big numbers there. Big numbers in DIFFERENT spots means no overlap, so the score is 0.

**Formal phrase (mapped onto what you did):** "the sum of the element-wise products of two vectors." Element-wise products = the matching-spot multiplications. The sum = the adding-up step.

### Your two checks
- A = [3, 1, 2], B = [1, 5, 4]: spot products [3, 5, 8], total 16. **Correct.**
- [5, 0, 0] and [0, 7, 0]: total 0, because every spot has a 0 on one side. **Correct reason.**

### New syntax: `torch.dot(a, b)`
- Does `(a * b).sum()` in one call.
- Works on plain 1-D lists only (shape (3,)).
- Numbers must be floats (hence `2.` not `2`).

### Hands-on: `Dot_Product_Practice.py`
Toy lists (invented for today, NOT VALUEs):

| word | list |
|---|---|
| bank (the looker) | [2, 1, 1] |
| river | [1, 2, 2] |
| sat | [1, 1, 1] |
| watched | [0, 1, 1] |

- You predicted 6., 4., 2. in writing **before running**.
- Real output: `tensor(6.)`, `tensor(4.)`, `tensor(2.)`. **Matched.**
- Those are the same RAW SCORES we had been handing you.
- Your explanation: "multiplies their values in the list and then adds them up." Right idea. Sharpened: say **matching spots**, because VALUE is a reserved label for the 1.0 / 5.0 / 5.0 column.

---

## 2. The whole chain, now that every piece is real (read-along on river)

| step | what happens | river's number |
|---|---|---|
| 1 | dot product of bank's list with river's list | 6 (RAW SCORE) |
| 2 | e^ of the RAW SCORE | 403.43 |
| 3 | divide by the total of all three e^ numbers | 403.43 / 465.42 = 0.8668 (WEIGHT) |
| 4 | WEIGHT × river's VALUE (1.0) | 0.8668 (CONTRIBUTION) |
| 5 | add river's, sat's and watched's CONTRIBUTIONs | 1.5327 (NEW VALUE) |

Steps 2 and 3 together are **softmax**: RAW SCORE goes in, WEIGHT comes out.

---

## 3. Your own-words restatement of the chain

**Right:**
- The ORDER was perfect: dot product → e^ → divide → multiply → sum.
- "WEIGHT × VALUE = CONTRIBUTION, sum the CONTRIBUTIONs = NEW VALUE, which represents bank." Word-for-word right.

**Fix 1 (wording): the e step.**
You wrote "raise them to the power of e." Your own parenthesis had the mechanism right: e (2.718) multiplied by itself, with the RAW SCORE saying HOW MANY times. For river: e × e × e × e × e × e = 403.43. Only base and exponent were flipped.
Formal phrase: **"e raised to the power of the RAW SCORE"** (e is the base, the RAW SCORE is the exponent).

**Fix 2 (logic): the divide step.**
You said we divide by "the total number of numbers." You then tested it yourself with calculator screenshots, and all four top lines were right:

| e^ number | ÷ 3 |
|---|---|
| 403.43 | 134.4766… |
| 54.60 | 18.2 |
| 7.389 | 2.463 |
| **sum** | **155.1396…** |

A GROUP of WEIGHTs must add up to **1**. 155.14 fails that, so dividing by the count fails your own rule. Your WHY was right: "we want decimal numbers that add up to 1."
**Not yet closed:** stating in your own words what we divide by instead, and what that number is made of. (Step 3 of the table has it in plain sight.)

---

## 4. Where we stopped (honest stop, respected)

Posed but unanswered when you stopped:
1. On the calculator: 403.43 + 54.60 + 7.389. What do you get, and does it match the bottom number in step 3?
2. One typed sentence: what are we dividing by, and what is that number made of?
3. Divide sat's 54.60 by that number. What do you get, and which label does it carry?

Also open: `torch.stack`. You said you have not worked with it. Parked on purpose, one new idea at a time. It is the next piece of syntax we need to run this whole chain in one file.

`Self_attention_one.py` (Day 147) is still not typed or run.

---

## 5. Self-Attention progress

| step | status |
|---|---|
| 1. Dot product / where RAW SCORES come from | **CLOSED (Day 154)** |
| 2. Query / key / value | not started |
| 3. Multi-head attention | not started |

Transformer category: after self-attention + multi-head, **4 subcategories** remain: positional encoding, encoder-decoder, modern improvements (Flash Attention, KV caching, MoE), and reading the paper off-stream. Then Project 3.

---

## 6. Files

- `Dot_Product_Practice.py`: typed and run today (Phase_three/Python_files).
- Earlier this phase: `Softmax_dim_practice.py`, `Bank_softmax_practice.py` (Day 153), `Transformer_practice_one.py`, `DataLoader_practice_one.py`.

---

## 7. Stream-safety and copyright notes (standing)

- Nothing sensitive appeared today. The terminal prompt and tracebacks still show your Windows user-folder path under the OneDrive Desktop location. Your call whether that is public.
- Everything used today was hand-invented toy lists, calculator arithmetic, and your own code. No outside datasets, images, or text. The 2017 paper stays off screen; we explain its ideas in our own words.

---

## 8. Next stream (Day 155)

1. Motivating opener, wait for the exact trigger, stream-safety flag first.
2. Quick recap, plus one check on GROUP/ROW/COLUMN under `dim`.
3. Close the divide step first (the three questions in section 4), then your one-try restatement of the chain with river's numbers.
4. `torch.stack` from scratch, then run the whole chain in one file.
5. Query / key / value, introduced by the hole it fills.
