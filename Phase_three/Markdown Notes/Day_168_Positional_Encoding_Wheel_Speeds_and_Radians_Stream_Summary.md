# Day 168 – Positional Encoding: Two Tags, Slow Wheels, and Radians

**Series:** AI Engineering for 365 Days
**Where:** Phase 3 → The Transformer Architecture → Positional Encoding
**Progress:** Positional Encoding is now **5 steps closed, 2 left** (Step 6 formula = in progress, Step 7 code). The category grew from 6 to 7 steps because "different wheel speeds" turned out to be its own step.

Everything used today was hand-made (toy numbers, a wheel picture, calculator arithmetic). Nothing was taken from the paper or any outside source.

---

## One-breath recap (from Day 167)

- Attention is **order-blind**: swap two words and nothing in the chain changes.
- Fix: **add a position list** to each embedding *before* it goes into W_Q, W_K and W_V.
- Counting (1, 2, 3 ... 500) fails because big numbers **drown** the embedding. A good position list is **small** and **different for every position**.
- Wheel with a dot on the rim: **HEIGHT** (sine) = where the dot lands on an upright ruler, **SIDEWAYS** (cosine) = where it lands on a flat ruler.

---

## Step 4 – Why TWO tags (HEIGHT + SIDEWAYS)? ✅ CLOSED

| TURN | HEIGHT | SIDEWAYS | the PAIR |
|---|---|---|---|
| 0 | 0 | 1 | (0, 1) |
| 90 | 1 | 0 | (1, 0) |
| 180 | 0 | -1 | (0, -1) |
| 270 | -1 | 0 | (-1, 0) |

- HEIGHT alone collides at 0 and 180. SIDEWAYS alone collides at 90 and 270.
- The **PAIR** gives four different lists, no repeats.
- **Correction to remember:** the pair is two numbers kept **side by side as a list**. They are NOT added to each other (adding brings the collisions back: both 0 and 90 would sum to 1). The only adding is the position list added to the **embedding**.

**Formal phrasing, mapped:** *"The pair (sin θ, cos θ) uniquely identifies the angle within one full turn."*

| Words | Meaning here |
|---|---|
| the pair | one row of the table |
| uniquely identifies | no two rows match |
| within one full turn | 0 up to 360 |

---

## Step 5 – Different wheel speeds ✅ CLOSED

**Problem:** one wheel repeats after a full turn. If each word turns it 90 degrees, word 5 gets the same pair as word 1, and word 6 gets word 2's pair. One wheel tells only **4 positions** apart.

**Fix:** add a slower wheel (30 degrees per word, repeats after 12 words). Each position list now has four numbers:
`[fast HEIGHT, fast SIDEWAYS, slow HEIGHT, slow SIDEWAYS]`

| Word | position list |
|---|---|
| word 1 | [0, 1, 0, 1] |
| word 5 | [0, 1, 0.866, -0.5] |

Same fast pair, different slow pair → different full lists.

**The math in the middle (EXAMPLE ONLY):** embedding [1, 2, 0, 1], W_K = [[1, 0], [0, 1], [1, 1], [2, 0]]

| | list going in | KEY coming out |
|---|---|---|
| word 1 | [1, 3, 0, 2] | [5, 3] |
| word 5 | [1, 3, 0.866, 0.5] | [2.866, 3.866] |

- Word 1, column 1: 1×1 + 3×0 + 0×1 + 2×2 = 5. Column 2: 1×0 + 3×1 + 0×1 + 2×0 = 3.
- Word 5, column 1: 1×1 + 3×0 + 0.866×1 + 0.5×2 = 2.866. Column 2: 1×0 + 3×1 + 0.866×1 + 0.5×0 = 3.866.

**Key idea:** the slow wheel made the KEY **DIFFERENT**. It did not make it smaller, bigger, or "grow slowly". (One number went down, the other went up. Which way is just what the arithmetic does.) "Slow" describes how fast the **wheel turns**, not how the KEY changes.

**Formal phrasing, mapped:** *"Multiple sinusoids of different frequencies give each position a unique encoding, so the resulting keys differ."*

| Words | Meaning here |
|---|---|
| multiple sinusoids | the fast and slow wheels |
| different frequencies | different turn speeds |
| unique encoding | no two full lists match |

With both wheels, the 4-number list only repeats after **12 words**. More wheels, each slower than the last, stretch that further. That stretching is what the formula does.

---

## Step 6 – The formula (IN PROGRESS)

### Piece 1: Radians ✅ CLOSED
Degrees (360 per turn) are just a number people picked. The computer's sine and cosine use **radians**: the TURN measured as the **distance the dot travels along the rim** of a radius-1 wheel.

| how far around | radians |
|---|---|
| quarter turn | 1.57 |
| half turn | 3.14 |
| three-quarter turn | 4.71 |
| full turn | 6.28 |

- Full turn = 6.28 (that is 2 × 3.14159..., and 3.14159... is called π; the computer already knows π).
- Same wheel, same turns, new unit (like miles vs kilometres). **Memorize nothing**, the computer converts.
- Your slow wheel: 30 degrees = 1/12 of a turn = 6.28 ÷ 12 = **0.5236 radians per word**.
- Your check: one-eighth of a turn = 6.28 × 1/8 = 0.785 → rounded to 2 decimals = **0.79** (round, never chop).

**Formal phrasing, mapped:** *"An angle in radians is the length of the arc it cuts on the unit circle."* (angle = the TURN, arc = the stretch of rim travelled, unit circle = our radius-1 wheel)

### Piece 2: How far a word's wheel has turned (taught, question still open)
- New label: **POSITION** = the word's place counted from **0** (word 1 is position 0).
- **TURN = POSITION × turn per position**

| POSITION | TURN (radians) | the PAIR (HEIGHT, SIDEWAYS) |
|---|---|---|
| 0 | 0 × 0.5236 = 0 | (0, 1) |
| 1 | 1 × 0.5236 = 0.5236 | (0.5, 0.866) |
| 2 | 2 × 0.5236 = 1.0472 | (0.866, 0.5) |
| 3 | 3 × 0.5236 = 1.5708 | (1, 0) |
| 4 | 4 × 0.5236 = 2.0944 | (0.866, -0.5) |

**Formal phrasing, mapped:** *"The angle is the position multiplied by the angular frequency."* (angle = TURN column, position = POSITION column, angular frequency = turn per position, 0.5236)

---

## Open question (re-posted fresh next stream)
Using the same slow wheel (0.5236 radians per position): what is the TURN at **position 6**? Show the multiplication, round to 2 decimals, then say which row of the radians table it matches.

---

## Words to watch
- **PAIR** = side by side, never added.
- **Slow WHEEL**, not "slow key". The KEY is what comes OUT of W_K.
- Slow wheel → KEY **different** (not smaller, not bigger).
- **Round**, don't chop, to the decimal places asked.

---

## Next stream (Day 169)
1. Finish Step 6 piece 2 (the position-6 question above).
2. Step 6 piece 3: the real formula, built from the problem (many wheels, each slower than the last), every symbol mapped to small hand-made numbers, then the formal phrasing.
3. Step 7: the code (build the position table with torch, add it to embeddings, check shapes).

## Still ahead after Positional Encoding
Encoder-decoder / cross-attention → Flash Attention, KV caching, MoE → Dataset gap-fill → **Project 3**.
