# Day 198: Refresher Sweep + Embedding Lookup Shape (Stream Summary)

**Series:** AI Engineering for 365 Days | **Day:** 198 / 365 (your count; matches the record)
**Category:** Phase 3 → Project 3 → Step 4 → Part E (the Block as a class)
**Stream type:** refresher sweep + one foggy part cleared. No code was typed this stream.

---

## 1. Stream at a glance

| Order | What happened | Result |
|---|---|---|
| 1 | Trigger, opener, recap (Parent/Child, the keeping place, the Block's two lists, count) | done |
| 2 | Day 197 idea 4 check re-posted fresh (Check 1 layer norm lists, Check 2 ReLU) | Check 2 half right; Check 1 answer given |
| 3 | Full refresher sweep on ONE sentence, "the cat sleeps" (9 sections) | done |
| 4 | You named 5 foggy parts | listed in section 4 |
| 5 | Fog 1: the embedding LOOKUP shape | LANDED |
| 6 | Vocabulary question: "what do you mean by lookup table?" | cleared (it is the TABLE itself) |
| 7 | Check on new numbers `nn.Embedding(13, 4)`, IDs shape [3, 6] | TABLE right; LOOKUP told plainly |
| 8 | Exhausted stop, files requested | honored immediately |

---

## 2. Day 197 checks (idea 4: which tools hold learnable numbers)

**Check 2 (ReLU).** Your answer: "it leaves the numbers as is and only 0s out negative numbers." That is WHAT ReLU does (right). The missing half is WHY the nudge step has nothing to change: ReLU **stores nothing**. Its rule is fixed, so there is no number inside it to nudge.
**TEST:** does the tool STORE numbers that are NOT computed from the word it is handed? ReLU: no.

**Check 1 (layer norm lists).** After the divide step the word line is [-1, 1].
Multiply spot by spot by the multiply list [2, 3]: [-2, 3]. Add the add list [1, 0]: **[-1, 3]**.
You skipped this one (fine); answer given.

---

## 3. The refresher sweep (follow "the cat sleeps" from text to finished Block)

### 3.1 Words become numbers
- **Vocabulary** = the numbered word list, each DIFFERENT word once. **ID** = a word's number.
- `the 0, cat 1, sleeps 2, dog 3, runs 4, frog 5, jumps 6, bird 7, sings 8`, size 9.
- **Encode** (the lookup, NOT the transformer encoder): "the frog jumps" → [0, 5, 6]. **Decode**: [0, 1, 2] → "the cat sleeps".
- The model only sees numbers.

### 3.2 The guessing game (next-word prediction)
| | Value |
|---|---|
| Sentence IDs | [0, 1, 2] |
| Input = `ids[:-1]` | [0, 1] |
| **Target** (the hidden right answer) = `ids[1:]` | [1, 2] |

- n words give n-1 guesses. A **slice** includes the start, excludes the stop.
- **Batch** = a small group handled together. 4 sentences, batch size 2 → 2 passes. Pass 1: input [[0,1],[0,3]], target [[1,2],[3,4]], shape [2, 2].
- `__len__` = how many items. `__getitem__(i)` = item i (from 0).

### 3.3 Embedding
- The **TABLE** (the lookup table): one ROW per vocabulary word, one COLUMN per number describing a word. Columns = **d_model**.
- `nn.Embedding(9, 6)` = table [9, 6]; it never changes with the IDs you pass.
- **LOOKUP** = the rows you get back. Rule: **shape of the IDs you pass + [d_model] at the end**.
- [0,1,2] → [3, 6]. [[0,1],[0,3]] → [2, 2, 6].
- Formal: *"An embedding layer maps each token ID to a learnable dense vector."*

### 3.4 Position list
- The table looks each ID up ALONE, so "the cat" and "cat the" would look the same. Fix: a fixed line per spot in the sentence, made by a formula (sin and cos), never trained, ADDED spot by spot. Shape unchanged.
- d_model 4: spot 0 = [0, 1, 0, 1]; spot 1 = [0.8415, 0.5403, 0.0100, 1.0000].
- **Broadcasting** (reuse the smaller tensor across the extra lines): compare shapes FROM THE RIGHT END. Words [2, 2, 8] + positions [2, 8] works → [2, 2, 8].

### 3.5 Attention (word 1 from Day 196, d_k = 2)
**QUERY** = what the word asks. **KEY** = the label it shows. **VALUE** = what it hands over.

| Step | Word 1's line |
|---|---|
| RAW SCORE (match number) = `q @ k.T` | [7, 3, 4] |
| scale: divide by √d_k = 1.4142 | [4.9497, 2.1213, 2.8284] |
| causal mask hides word 2 | [4.9497, 2.1213, -inf] |
| softmax → WEIGHT (share that adds to 1) | [0.9442, 0.0558, 0] |
| `weights @ v` = 0.9442 x [5,1] + 0.0558 x [2,6] | [4.8326, 1.2790] |

- **Why scale:** [2, 0] → [0.8808, 0.1192], but [8, 0] → [0.9997, 0.0003] (too sharp).
- **Why -inf BEFORE softmax:** softmax divides by the SUM of ALL e^ numbers, hidden word included. Raw [3, 1, 2], last word hidden: Way A (softmax, then zero) leaves 0.7552 = quietly WRONG. Way B (-inf first) gives [0.8808, 0.1192, 0] = 1.0000.
- **Code chain:** `tril` (staircase) → `hide = mask == 0` → `masked_fill(hide, float('-inf'))` → `softmax(..., dim=-1)`.
- Formal: *"Masked scaled dot-product attention: scores are scaled, future positions set to negative infinity, a softmax turns each row into weights. The output is a weighted sum of the value vectors."*

### 3.6 nn.Linear (the multiply layer)
- `nn.Linear(2, 3)` = GRID [3, 2] (one LINE per output spot) + BIAS (one add-on number per output spot). `layer(word)` = `word @ grid.T + bias`.
- This grid is NOT the attention WEIGHT (both are just called "weight").
- Seed 42, word [5, 2], output spot 0: 5 x 0.5406 = 2.7030; 2 x 0.5869 = 1.1738; sum 3.8768; minus 0.3443 = 3.5325 (printed 3.5326 = same number before rounding).
- Grid and bias start RANDOM; the nudge step changes them = **learnable**.

### 3.7 Feed-forward + ReLU
Same tiny MLP on EACH word line; shape in = shape out. ReLU: negatives become 0.

| Step | Math | Out |
|---|---|---|
| `word @ W_1` | 5·1+2·0, 5·(-1)+2·1, 5·2+2·1 | [5, -3, 12] |
| ReLU | -3 becomes 0 | [5, 0, 12] |
| `@ W_2` | 5·1+12·0, 5·0+12·1 | [5, 12] |

### 3.8 Residual and layer norm
- **Residual:** `word + ff_out` = [5, 2] + [5, 12] = [10, 14]. It can only add a correction, never erase the word.
- **Layer norm** per word line: mean 12 → centered [-2, 2] → squares [4, 4] → average 4 → spread 2 → divide → [-1, 1]. All of that is COMPUTED from the word.
- Then it multiplies by a **learnable multiply list** (starts [1, 1]) and adds a **learnable add list** (starts [0, 0]).
- `nn.LayerNorm(n)`: n = the LAST number of the shape (d_model), NOT the number of words. It only CREATES the tool; `norm_layer(added)` computes.
- Formal: *"Add & Norm: a residual connection followed by layer normalization; each token's vector is normalized to zero mean and unit variance, then scaled and shifted by learned parameters."*

### 3.9 The Block as a class
- **nn.Module** = the blueprint for your own tool. `forward` = what the tool does; calling the object runs it (`tool(x)`, never `tool.forward`).
- **`super().__init__()`** = FIRST line of `__init__`: runs the parent's setup (the empty keeping place `_modules`), then yours. Without it your setup REPLACES the parent's. `__setattr__` files every `self.name = tool` into the keeping place; that is how the nudge step later finds every learnable number.
- **Build once, use many:** tools made in `__init__`, stored on `self`, used in `forward`.
- **8 tools:** 3 Linear (Q, K, V), 2 Linear (feed-forward), 1 ReLU, 2 LayerNorm.
- **`forward` order:** masked attention → add back → layer norm → feed-forward → add back → layer norm. One word line in, one out: [3, 2] in → [3, 2] out.
- **Learnable test:** Linear yes, LayerNorm yes, ReLU NO → 7 of 8 hold learnable numbers.
- Formal: *"Linear layers have learnable weights and biases; layer normalization has a learnable gain and bias; ReLU is parameter-free."*

---

## 4. The five foggy parts YOU named

| # | Foggy part | Status |
|---|---|---|
| 1 | Embedding LOOKUP shape ([0,1,2] → [3, 6]; [[0,1],[0,3]] → [2, 2, 6]) | **LANDED** ("I actually got it") |
| 2 | Broadcasting (words [2, 2, 8] + positions [2, 8]) | NEXT (Day 199) |
| 3 | Layer norm's learnable multiply and add lists | pending |
| 4 | `nn.LayerNorm(n)`: n = the LAST number of the shape | pending |
| 5 | The Block's 8 tools + forward order + [3, 2] in / [3, 2] out | pending |

---

## 5. Fog 1 in detail: the LOOKUP shape (hand-made EXAMPLE, practice text "a bee hums / a fox buzzes")

`nn.Embedding(5, 3)` = TABLE [5, 3]:

| ID | word | its row (3 numbers) |
|---|---|---|
| 0 | a | [1, 0, 2] |
| 1 | bee | [4, 1, 0] |
| 2 | hums | [0, 3, 3] |
| 3 | fox | [2, 2, 1] |
| 4 | buzzes | [5, 0, 1] |

| IDs passed | IDs' shape | + d_model 3 | Lookup result |
|---|---|---|---|
| [1, 2] | [2] | [2] + [3] | [[4,1,0],[0,3,3]], shape **[2, 3]** |
| [[1, 2], [3, 0]] | [2, 2] | [2, 2] + [3] | [[[4,1,0],[0,3,3]],[[2,2,1],[1,0,2]]], shape **[2, 2, 3]** |

**TEST:** write the IDs' shape, then stick d_model on the END. Never touch the table's shape.

**Check on new numbers:** `nn.Embedding(13, 4)`, IDs of shape [3, 6] (3 sentences, 6 IDs each).
- TABLE: **[13, 4]** (you answered this right: 13 rows = words, 4 columns = d_model).
- LOOKUP: **[3, 6, 4]**. Count check: 18 IDs x 4 numbers = 72 numbers = 3 x 6 x 4.

---

## 6. Vocabulary note: "lookup table"

You asked what "lookup table" means. My loose wording: I used TABLE and LOOKUP as two words, and "lookup table" is just the everyday name for the **TABLE** itself.

| | What it is | Bee example |
|---|---|---|
| **TABLE** (the lookup table) | the stored grid you look IN | 5 stored rows, shape [5, 3] |
| You pass | an ID (the spot number) | 3 |
| **LOOKUP** | the act of fetching, and what comes back | the row at spot 3 = [2, 2, 1] |

Formal: *"A lookup table maps a key to a stored value."* Here the key is the token ID and the stored value is that word's row of d_model numbers.

---

## 7. Formal phrasing so far (use in chat)

| Plain | Formal |
|---|---|
| ID → row of d_model numbers | "An embedding layer maps each token ID to a learnable dense vector." |
| scale, hide future, softmax, mix VALUEs | "Masked scaled dot-product attention ... a weighted sum of the value vectors." |
| grid + bias | "A linear layer applies a learned affine transformation: output = input times a weight matrix, plus a bias." |
| same small MLP per word | "A position-wise feed-forward network applies two linear transformations with a ReLU in between, independently to each token's vector." |
| add back + layer norm | "Add & Norm: a residual connection followed by layer normalization ..." |
| nn.Module | "An nn.Module is the base class for neural network components; a subclass defines its computation in forward, and calling the instance invokes forward." |

---

## 8. Open items and count

**Still open (re-post fresh next stream):** `nn.Embedding(16, 5)` with IDs of shape [4, 3]: what are the TABLE shape and the LOOKUP shape?

**Part E status**

| Idea | What | Status |
|---|---|---|
| 1 | nn.Module + forward | CLOSED (Day 197) |
| 2 | super().__init__() | CLOSED at exposure level (Day 197) |
| 3 | tools built once in `__init__` | CLOSED, gist right (Day 197) |
| 4 | the Block = two lists; which tools hold learnable numbers | re-exposed Day 198; Check 2 half right; fogs 3 to 5 pending |
| program | the Block class in FIX-IT mode | not started |

**Project 3 (generate): 7 steps, 3 CLOSED, 4 remaining**

| # | Step | Status |
|---|---|---|
| 4 | ONE block in code | Parts A-D CLOSED; Part E in progress |
| 5 | Stack the blocks + output layer | not started |
| 6 | Training loop | not started |
| 7 | Generate text + check | not started |

**Next stream (Day 199):** trigger, short recap, then fog 2 (broadcasting) with a small table of real numbers, then fogs 3, 4, 5, then the FIX-IT Block program.

*All numbers, words and tables in this stream are hand-invented toy examples (copyright-free). No credentials or private files appeared on screen.*
