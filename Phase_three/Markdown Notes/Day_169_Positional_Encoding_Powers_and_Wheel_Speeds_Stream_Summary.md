# Day 169: Positional Encoding, Powers and Wheel Speeds (Stream Summary)

**Series:** AI Engineering for 365 Days
**Category:** Phase 3 → The Transformer Architecture → Positional Encoding → Step 6 (the formula)
**Suggested stream title:** Positional Encoding: Powers and Wheel Speeds (Day 169/365) | AI Engineering for 365 Days [Horizontal Stream]
**Stream-safety note:** the terminal prompt and tracebacks show the Windows user-folder path (includes the Windows account name). Public or not is your call. No credentials, tokens or `.env` content came up today.
**Copyright note:** everything today was hand-made (analogies, toy numbers, calculator arithmetic). Nothing from the 2017 paper was shown or quoted.

---

## 1. Scoreboard

| Item | Status |
|---|---|
| Step 6, piece 1: radians | CLOSED (Day 168) |
| Step 6, piece 2: TURN = POSITION × turn per position | CLOSED today |
| Step 6, piece 3: the formula | IN PROGRESS (see section 3) |
| Step 7: the code | NOT STARTED |

Positional Encoding: 5 steps closed, 2 left (Step 6 and Step 7).

---

## 2. Piece 2 closed: TURN = POSITION × turn per position

The slow wheel turns **0.5236 radians per position**. At **position 6**:

| Part | Value |
|---|---|
| Multiplication | 6 × 0.5236 = 3.1416 |
| Rounded to 2 decimals | 3.14 |
| Matching row of the radians table | **half turn** |

You checked the table instead of memorizing it. Nothing here needs memorizing: keep the shape of the idea and let the table or computer give the numbers.

Radians table (rim distance of a radius-1 wheel):

| Turn | Radians |
|---|---|
| nothing | 0 |
| quarter | 1.57 |
| half | 3.14 |
| three-quarter | 4.71 |
| full | 6.28 |

---

## 3. Piece 3 so far: how a real list gets MANY wheels

### 3a. The problem
Two wheels (90 and 30 degrees per word) make the full list repeat after 12 words. A real sentence can be thousands of words long, so we need many wheels, each slower than the one before.

### 3b. Counting spots in the position list
One wheel hands over two numbers, (HEIGHT, SIDEWAYS), side by side.

| Wheels | Spots in the position list |
|---|---|
| 1 | 2 |
| 2 | 4 |
| 3 | 6 |
| 4 | 8 |

**Spots = 2 × number of wheels.** That count has to match the embedding size so the two lists can be added.

### 3c. When does the WHOLE list repeat?
Think of a clock with three hands. The second hand points at the same place every 60 seconds, but the whole clock face only repeats when the slowest hand is home too. The same is true for the wheels: the whole list repeats only when **every** wheel is home at once.

| Wheel (toy example) | Degrees per position | Repeats after |
|---|---|---|
| 1 | 90 | 4 |
| 2 | 30 | 12 |
| 3 | 10 | 36 |
| 4 | 1 | 360 |

More wheels means a longer list. Slower wheels mean a later repeat.

**Status: closed at EXPOSURE level, by your own call.** You said you understood it but could not yet explain it to someone, and that more use in the next topics would let it settle into long-term memory. That plan is good. It comes back in Step 7 as real numbers, and one own-words check ("why do slower wheels stretch the repeat?") is planned AFTER the code, not before.

**Honest simplification:** the 90 / 30 / 10 / 1 degree wheels were hand-picked toy wheels with whole-number repeats. The real recipe's speeds are in radians (1 and 0.01 in the example below), so their repeats are at about 6.28 and 628 positions, not whole numbers. The idea is unchanged: slower wheel, later repeat.

### 3d. Powers (you already knew them)
- 10³ = 10 × 10 × 10 = **1000**
- 10⁴ = 10 × 10 × 10 × 10 = **10,000**

A power just says how many times to multiply.

### 3e. Speeds from a power: divide by the SAME number each time
The hand-picked speeds had no pattern (÷3, ÷3, ÷10). A fixed step fixes that. EXAMPLE ONLY (each wheel 10 times slower than the one before):

| Wheel | Divided by 10 how many times | Speed (radians per position) |
|---|---|---|
| A | 0 times (1 ÷ 10⁰) | 1 |
| B | 1 time (1 ÷ 10¹) | 0.1 |
| C | 2 times (1 ÷ 10²) | 0.01 |
| D | 3 times (1 ÷ 10³) | 0.001 |
| E | 4 times (1 ÷ 10⁴) | 0.0001 |

**Speed = 1 ÷ 10^power.** The power counts how many times we divided by 10. Your answer for wheel E, 0.0001, was right.

### 3f. Fixed end, even spacing
Always dividing by 10 would freeze wheel 100 at 1 ÷ 10⁹⁹. So the recipe fixes where the slow end lands (about 10,000 times slower) and spreads the wheels evenly along the way:

**power = 4 × (wheel number counted from 0 ÷ number of wheels)**

| Wheels | Wheel (from 0) | Power | Speed |
|---|---|---|---|
| 4 | 0, 1, 2, 3 | 0, 1, 2, 3 | 1, 0.1, 0.01, 0.001 |
| 2 | 0 | 4 × 0 ÷ 2 = 0 | 1 ÷ 10⁰ = 1 |
| 2 | 1 | 4 × 1 ÷ 2 = 2 | 1 ÷ 100 = 0.01 |

Your wheel-1 answer (power 2, speed 0.01, with the 1 ÷ 100 step written out) was right. The 2-wheel speeds are **1 and 0.01**.

### 3g. Turning a speed into numbers in the position list
For ONE wheel at ONE position:

1. TURN = POSITION × speed
2. HEIGHT = sin(TURN)
3. SIDEWAYS = cos(TURN)

HEIGHT and SIDEWAYS sit side by side, never added. Put the Windows Calculator in **RAD** mode.

Worked at **position 3**, two wheels (speeds 1 and 0.01):

| Wheel | Speed | TURN = 3 × speed | HEIGHT | SIDEWAYS |
|---|---|---|---|---|
| 0 | 1 | 3 | sin(3) = 0.1411 | cos(3) = -0.9900 |
| 1 | 0.01 | 0.03 | sin(0.03) = 0.0300 | cos(0.03) = 0.9996 |

Position list at position 3 (4 spots = 2 × 2 wheels):

| Spot 1 | Spot 2 | Spot 3 | Spot 4 |
|---|---|---|---|
| 0.1411 | -0.9900 | 0.0300 | 0.9996 |
| wheel 0 HEIGHT | wheel 0 SIDEWAYS | wheel 1 HEIGHT | wheel 1 SIDEWAYS |

Wheel 1 barely moved (0.03 radians in 3 positions). That is what a slow wheel looks like.

---

## 4. Formal phrasing (after the plain version)

| Plain | Formal |
|---|---|
| Each wheel gives HEIGHT and SIDEWAYS, 2 spots | Each frequency contributes a sine and a cosine dimension |
| Spots = 2 × wheels, must match the embedding size | Encoding dimension = d_model, so it can be added element-wise |
| The whole list repeats only when every wheel is home | The encoding is periodic only when every component has finished a whole number of cycles |
| Speed (radians per position) | Angular frequency |
| TURN = POSITION × speed | Phase = position × frequency |
| Speed = 1 ÷ 10^power, power counted from 0 | Frequencies form a geometric progression (fixed ratio between neighbours) |
| Slower wheels, later repeat | Lower frequencies have longer wavelengths, so distant positions stay distinguishable |

---

## 5. Free notes from today (no extra rounds)

1. **"Divided it by 1" for wheel E.** The number 0.0001 was right, but the sum is **1 ÷ 10,000**, not 10,000 ÷ 1. This word flip changes the meaning (10,000 ÷ 1 would be a very FAST wheel).
2. **Expansion skipped for 10⁴.** Write it once when asked: 10 × 10 × 10 × 10 = 10,000.
3. **Both wheels asked, one answered.** For the 2-wheel question wheel 1 was done; wheel 0 gives power 0, speed 1.
4. **Position 6 multiplication** was not shown (6 × 0.5236 = 3.1416). Logic right.
5. **Method lesson (SENSEII's side):** the first re-explanation of the "2 spots / whole list repeats" paragraph still held four ideas and did not land. The second one, in two small parts, did. From now on: when you say you did not understand, ONE idea per message, one small table, no question inside it.

---

## 6. Still open (posted fresh next stream)

The question you stopped on, so you can think about it between streams if you want:

> Two wheels with speeds **1** and **0.01**. At **position 2**, take **wheel 0**. Write the multiplication for the TURN, then HEIGHT = sin(TURN) and SIDEWAYS = cos(TURN), each rounded to **4 decimals**. Calculator in RAD. Calculator screenshots are fine for the arithmetic, but type the labels yourself.

Tired stops are not skip attempts. It comes back fresh.

---

## 7. What comes next

| Order | Piece |
|---|---|
| 1 | Close the position-2 question |
| 2 | Step 6, rest of piece 3: the real formula written in your own variables (position, wheel number, number of wheels, d_model = 2 × wheels), tiny d_model = 4 so the hand math stays at two wheels, then formal phrasing |
| 3 | Step 7: the code (build the position table with torch, add it to the embeddings, check shapes). New syntax: `torch.arange`, `torch.sin`, `torch.cos` (SENSEII writes, you type, then explain what happens inside) |
| 4 | Cold checks on earlier ideas |
| 5 | After Positional Encoding: encoder-decoder, then Flash Attention / KV caching / MoE, then a Dataset gap-fill, then Project 3 |

---

## 8. One-line keepers (the shape, not the numbers)

- Spots in the position list = 2 × number of wheels.
- The whole list repeats only when every wheel is home together.
- Speed = 1 ÷ 10^power (the power counts how many times we divide by 10).
- Per wheel: TURN = POSITION × speed, then HEIGHT = sin, SIDEWAYS = cos, side by side.
- You do not memorize numbers. The computer gives them.
