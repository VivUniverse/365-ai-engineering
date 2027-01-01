# Day 167 — Positional Encoding: Why Order Matters, Position Lists, and Sine/Cosine from Scratch

**Series:** AI Engineering for 365 Days (Day 167/365)
**Category path:** Phase 3 (Deep Learning) -> The Transformer Architecture -> Positional Encoding
**Status at stream end:** Positional Encoding has 6 steps. **3 CLOSED, 3 left.** Step 4 (sine and cosine) is OPEN.

All numbers today were hand-invented (the ones marked EXAMPLE ONLY) or reused from your own earlier chain. Nothing was taken from the 2017 paper or any other outside source.

---

## 1. Where we started (recap)

- Three heads joined by `torch.cat` stay as three blocks that never mix.
- `W_O` (6 x 6) is the matrix that mixes them: 6 recipes, each reading ALL six spots.
- `final = joined_values @ W_O` gives `torch.Size([6])`, because the shape of the answer comes from the numbers OUT.
- Multi-Head Attention was CLOSED on Day 166.

Category switch: **Phase 3 -> The Transformer Architecture -> Positional Encoding** (piece 4 of the 6-piece transformer map).

## 2. Today at a glance

| Step | What it covers | Status |
|---|---|---|
| 1 | THE PROBLEM: attention can't see order | CLOSED |
| 2 | THE FIX IDEA: add a position list to each word's list | CLOSED |
| 3 | WHAT a good position list needs (and why counting fails) | CLOSED |
| 4 | SINE and COSINE from scratch | OPEN (sine understood, cosine taught, last question unanswered) |
| 5 | THE FORMULA, mapped onto numbers, plus formal phrasing | open |
| 6 | IN CODE: build the position table, add it, check shapes | open |

When you asked how many steps this category has, the first plan was 5 steps. Sine and cosine turned out to need teaching from scratch (you had never worked with trigonometry), so it became 6. After Positional Encoding, 3 pieces remain before Project 3: encoder-decoder, modern improvements (Flash Attention / KV caching / MoE), and the Dataset gap-fill.

---

## 3. Step 1 — The problem: attention can't see order (CLOSED)

You had said you needed positional encoding taught from scratch. The problem was shown with real numbers from your Day 159 chain:

| | Word 1 | Word 2 | Word 3 |
|---|---|---|---|
| Embedding | [1,1] | [2,0] | [0,1] |
| RAW SCOREs (word 1) | 10 | 4 | 8 |
| WEIGHTs | 0.8789 | 0.0022 | 0.1189 |

Word 1's NEW VALUE was [3.6475, 1.7665]. We swapped words 2 and 3 (same lists, new order).

**Your answer:** no change, "they are independent." RIGHT.
**Sharper reason (free note):** every word's KEY and VALUE are built from its own embedding alone, and nothing in the chain ever reads "I am word number 2." After the swap, the sum adds the same CONTRIBUTIONs in a different order, and addition doesn't care about order.

**Why it matters:** "the dog bit the man" and "the man bit the dog" use the same words, so attention hands every word the same NEW VALUE in both sentences. As built, attention sees a bag of words. The hole is the missing ORDER.

## 4. Step 2 — The fix idea: add a position list (CLOSED)

**The idea:** give every position its own small list, and add it to the word's embedding, spot by spot, BEFORE the list goes into W_Q, W_K, W_V.

EXAMPLE ONLY position lists: P1 = [1,2], P2 = [3,0], P3 = [0,4].

| | Position 1 | Position 2 | Position 3 |
|---|---|---|---|
| Original order | [1,1] + [1,2] = [2,3] | [2,0] + [3,0] = [5,0] | [0,1] + [0,4] = [0,5] |
| Swapped order | [1,1] + [1,2] = [2,3] | [0,1] + [3,0] = [3,1] | [2,0] + [0,4] = [2,4] |

The word with embedding [2,0] enters as [5,0] in one order and [2,4] in the other.

**Your answer:** attention treats the orders DIFFERENTLY, "but I do not know why." RIGHT verdict. You then asked to see the actual math in the middle (not only what goes in and what comes out). That was the right move, and here it is.

**The machine (W_K = [[1,0],[2,1]]):** each COLUMN is one recipe, partners never change.

| List IN | Recipe 1 (partners 1, 2) | Recipe 2 (partners 0, 1) | KEY OUT |
|---|---|---|---|
| [2,0] (no position list) | 2x1 + 0x2 = 2 | 2x0 + 0x1 = 0 | [2,0] |
| [5,0] (at position 2) | 5x1 + 0x2 = 5 | 5x0 + 0x1 = 0 | [5,0] |
| [2,4] (at position 3) | 2x1 + 4x2 = 10 | 2x0 + 4x1 = 4 | [10,4] |

**The mechanism:** the position list changes the numbers inside the list, and different numbers multiplied by the same partners give different sums.

**Knock-on for word 1:** list [1,1] + [1,2] = [2,3]. Through W_Q = [[2,1],[0,3]]: 2x2 + 3x0 = 4 and 2x1 + 3x3 = 11, so QUERY = [4,11].

| KEY | Dot product | RAW SCORE |
|---|---|---|
| [5,0] (original order) | 4x5 + 11x0 | 20 |
| [10,4] (swapped order) | 4x10 + 11x4 | 84 |

Same QUESTION, different KEY, different RAW SCORE, so the WEIGHTs and NEW VALUE change too. Position is never "seen". It rides in on the numbers.

**Wording corrections during this step (no extra rounds):**
- "Target value" belongs to TRAINING (the loss compares a prediction to the target; your Day 148 CrossEntropy work). Nothing is compared to anything in a forward pass.
- "Our original d_k" was the wrong label. The list going INTO W_K is the embedding plus the position list. d_k is how many numbers come OUT in one KEY.
- "Since we multiply, not just add" was the wrong reason. In Step 1 all the multiplication was already running and order stayed invisible. The ADD step is what makes order matter.
- You said you can't be expected to remember the Day 159 chain by day number. Fair: the numbers now go on screen.

**Where it landed:** "Ahhh, I see... before our word's list reaches W_K, it goes through another step where our embedding's list is added with our position's list." Step 2 CLOSED. (Cosmetic: "added to", not "added with".)

**Formal phrasing:**

| Plain words | Formal AI-engineer words |
|---|---|
| the word's list | token embedding |
| the position's list | positional encoding (a vector per position) |
| added spot by spot | element-wise addition |
| before W_Q, W_K, W_V | at the model's input, before the first attention layer |

> "Positional encodings are added element-wise to the token embeddings at the input of the model."

## 5. Step 3 — What a good position list needs (CLOSED)

**The obvious first idea: count.** Position n adds [n, n]. Tested on EXAMPLE ONLY embeddings:

| Where the word stands | The addition | List that reaches W_K |
|---|---|---|
| 2nd | [0.4, -0.9] + [2, 2] | [2.4, 1.1] |
| 500th | [0.4, -0.9] + [500, 500] | [500.4, 499.1] |

**Your answer:** the position's numbers are WAY louder (right). On what that does to the word's meaning you guessed "buffs it" (it doesn't, it DROWNS it).

Two different words at position 500 (EXAMPLE ONLY): A [0.4, -0.9] -> [500.4, 499.1] and B [-0.7, 0.3] -> [499.3, 500.3]. Both lists are roughly [500, 500]. At position 2 the same words give A = [2.4, 1.1] and B = [1.3, 2.3], still clearly different. Counting gets worse the further along a word stands. Formally: the positional signal **overwhelms** (dominates) the semantic signal.

**Your answer to "what should a good position list be like?":** "decimal numbers that still differentiate." Right idea. Closed.

**Two free notes:**
1. It's the **SIZE** that matters, not the decimal point (500.4 is a decimal and still huge). We want numbers on the same scale as the embedding's, roughly between -1 and 1.
2. What the position lists must tell apart is the **positions** (position 2's list vs position 500's list), not "piles of massive numbers."

| Plain words | Formal words |
|---|---|
| small, same scale as the embedding | bounded magnitude, so the signal doesn't dominate the token embedding |
| a different list for every position | a unique encoding per position |

## 6. Step 4 — Sine and cosine from scratch (OPEN)

Need: numbers that stay small forever but keep changing. You said you had never worked with trigonometry, so it was taught from zero.

**SINE — the wheel and the ruler:**
- A wheel with radius 1 and a dot painted on its rim, an upright ruler through the center (center = 0, top = +1, bottom = -1).
- **TURN** = how far the wheel has rotated (degrees). **HEIGHT** = where the dot lands on the upright ruler.

| TURN | Where the dot is | HEIGHT |
|---|---|---|
| 0° | right side, level with the center | 0 |
| 90° | the very top | 1 |
| 180° | left side, level with the center | 0 |
| 270° | the very bottom | -1 |
| 360° | back at the start | 0 |

Read the last column: **0, 1, 0, -1, 0**, then it repeats forever and never leaves the range -1 to 1. The name is **sine** (sin): sin(90°) = 1, sin(270°) = -1.

My first table had 13 rows and you said it didn't make sense and asked whether you must memorize it. **You memorize NOTHING.** The calculator and the code produce every number. What you keep is the SHAPE of the swing. You said you understood the concept (keeping in mind you memorized nothing). Exactly the goal.

**The hole in sine alone:** at 0° and 180° (EXAMPLE ONLY positions 1 and 2) the HEIGHT is 0 for both. **Your answer:** attention would not be able to differentiate them. RIGHT. (Free note: the same tag means the same number is added, so the same list reaches W_K and the same KEY comes out. Same mechanism as Step 2.)

**COSINE — the second tag:** a flat ruler left to right through the center (center 0, right +1, left -1). **SIDEWAYS** = where the dot lands on the flat ruler.

| TURN | HEIGHT (sin) | SIDEWAYS (cos) |
|---|---|---|
| 0° | 0 | 1 |
| 90° | 1 | 0 |
| 180° | 0 | -1 |
| 270° | -1 | 0 |

The pairs (HEIGHT, SIDEWAYS) are (0,1), (1,0), (0,-1), (-1,0): all different, so 0° and 180° are no longer twins. cos(0°) = 1, cos(180°) = -1.

| Plain words | Formal words |
|---|---|
| the wheel with radius 1 | the unit circle |
| the TURN | the angle θ |
| HEIGHT | sin(θ), the vertical coordinate on the unit circle |
| SIDEWAYS | cos(θ), the horizontal coordinate on the unit circle |
| the two tags together | the pair (sin θ, cos θ), which locates the point on the circle |

**Optional calculator check (not yet confirmed done):** Windows Calculator, Scientific mode, set to DEG: 30 then sin = 0.5; 90 then sin = 1; 180 then cos = -1.

**UNANSWERED QUESTION (stopped tired, honored immediately):** In your own words, why does having two tags (HEIGHT and SIDEWAYS) fix the problem that one tag alone had for the 0° and 180° positions? It will be re-posted fresh next stream.

---

## 7. Things to keep (and what NOT to memorize)

- Attention as built is order-blind: same words in a different order give the same NEW VALUEs.
- The fix: add a position list to the embedding, element-wise, BEFORE W_Q, W_K, W_V. Different list in = different KEY out.
- A good position list is small (same scale as the embedding) AND different for every position. Counting fails the first test.
- Sine and cosine are the HEIGHT and SIDEWAYS of a dot on a wheel. They stay between -1 and 1 and keep changing. Memorize no numbers.
- The embedding + position list is what goes INTO W_K. d_k is how many numbers come OUT of one KEY.

## 8. Next stream (Day 168) — suggested order, your answers decide

1. Motivating opener, trigger, stream-safety flag (terminal path), quick recap.
2. Re-post the unanswered question about two tags, close Step 4.
3. Step 5: the formula (the position's wheels turning at different speeds across the spots of the list), mapped onto small numbers with every symbol tied to a number. Radians vs degrees will be asked about and taught from scratch if new.
4. Step 6: build the table in code, add it to embeddings, check shapes.
5. Then 3 pieces remain before Project 3: encoder-decoder, modern improvements, Dataset gap-fill.

*Tired stop honored. You closed three steps and rebuilt the idea from the math up when the first explanation wasn't enough. That's the right way to learn it.*
