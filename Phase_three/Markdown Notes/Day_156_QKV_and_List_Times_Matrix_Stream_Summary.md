# Day 156 Stream Summary: Query / Key / Value and List × Matrix

**Series:** AI Engineering for 365 Days
**Where we are:** Phase 3 → The Transformer Architecture → Self-Attention → step 2 (Query / Key / Value)
**Stream length:** about 2 hours (new-material limit passed; stopped honestly, tired, coffee gone)
**Copyright note:** every number and example below is hand-invented. Nothing from the 2017 paper, no outside datasets.

---

## 1. What you closed today

| Topic | Status |
|---|---|
| Why one list per word fails (a word mostly listens to itself) | CLOSED |
| QUERY and KEY (who asks, who gets matched) | CLOSED |
| VALUE, the third list (what a word hands over) | CLOSED |
| List × matrix (dot product with each COLUMN) | CLOSED, fixed with code you typed |
| Three matrices turn ONE embedding into QUERY, KEY, VALUE | Taught, MATRIX NUMBERS vs WEIGHT answered |

Not reached (carries to Day 157): ROW/COLUMN re-check, own-words full chain, typing Q/K/V in code, `torch.stack`, multi-head attention.

---

## 2. The problem: one list per word

EXAMPLE ONLY: cat = [3, 1, 0], mat = [1, 2, 1].

- cat vs mat: 3×1 + 1×2 + 0×1 = **5**
- cat vs cat: 3×3 + 1×1 + 0×0 = **10**

Run the chain you already know:

- e^10 = 22026.47 and e^5 = 148.41
- SUM of the e^ numbers = 22174.88
- WEIGHT on itself: 22026.47 / 22174.88 = **0.9933**
- WEIGHT on mat: 148.41 / 22174.88 = **0.0067**

So cat takes 99.33% of its NEW VALUE from itself. Attention is meant to pull from OTHER words, so this defeats the purpose.

**Your honest answer:** "I could not come up with a guess." That is fine. We saw the answer first, then you restated it: two lists, one for what a word needs and one for what it is.

**Label note:** 0.9933 is a WEIGHT. As a percentage it is 99.33%, not "0.9933%".

---

## 3. QUERY, KEY, VALUE

| List | Job | Where it appears in the chain |
|---|---|---|
| QUERY | ASK (what is this word looking for) | dot with each KEY gives a RAW SCORE |
| KEY | BE MATCHED (the list a word wears so others can find it) | the other side of that dot product |
| VALUE | HAND OVER (what the word actually carries once found) | × WEIGHT gives a CONTRIBUTION, add up for NEW VALUE |

**Trophy sentence:** "The trophy didn't fit in the suitcase because it was too big."
"it" = QUERY (it is asking for a noun that was too big). Trophy = KEY (it is the word being matched). You got this right.

**Why VALUE is not just the KEY:** trophy and suitcase are both nouns that can be big, so their KEYs can look almost the same. Good, because "it" needs to find both. But finding a word is not the same as receiving what it means. The VALUE carries what makes trophy *trophy*.

Your final sentence, cleaned up: *the KEY is for being FOUND, the VALUE is for carrying what the word means once found.*

One-per-word point (your first VALUE answer): one RAW SCORE becomes one WEIGHT, so you need one VALUE per word. Bank example: three WEIGHTs (0.8668, 0.1173, 0.0159) × three VALUEs (1.0, 5.0, 5.0) = three CONTRIBUTIONs.

### The formal versions

| Plain | AI-engineer phrasing |
|---|---|
| One list per word makes a word match itself best, so attention copies its own information | *Using a single shared vector for both sides of the match makes the self-similarity score dominate, so self-attention gives each token a separate query vector and key vector.* |
| QUERY dot each KEY, softmax, then WEIGHT × VALUE and add up | *Each token's query is compared against every token's key to compute attention weights, and those weights mix the tokens' value vectors into the output.* |

| Formal phrase | Plain meaning | Example |
|---|---|---|
| single shared vector | one list per word | cat = [3,1,0] used for everything |
| self-similarity score dominates | a word matches itself best | cat vs cat = 10 beat cat vs mat = 5 |
| token | one word (a piece of text the model reads) | cat, mat, bank, river |
| query vector | the list a word uses to ASK | the QUERY |
| key vector | the list a word wears to be MATCHED | the KEY |
| attention weights | softmax of the RAW SCOREs | 0.8668, 0.1173, 0.0159 |
| mixes the value vectors | WEIGHT × VALUE, then add up | NEW VALUE 1.5327 |

---

## 4. List × matrix

**Labels:** MATRIX = a table of numbers. ROW = side by side. COLUMN = stacked (read straight down).

**The idea:** a list times a matrix means the dot product of the list with **each COLUMN**. One dot product per COLUMN, so the new list has one number per COLUMN.

EXAMPLE ONLY: x = [2, 3], W has 2 ROWs and 3 COLUMNs:

```
W =  1  0  2
     4  1  1
```

COLUMNs: [1,4], [0,1], [2,1]. Pair x's numbers with the COLUMN's numbers, first with top, second with bottom:

- 2×1 + 3×4 = 14
- 2×0 + 3×1 = 3
- 2×2 + 3×1 = 7

Result: **[14, 3, 7]**. Two numbers went in, three came out. The length of the result equals the number of COLUMNs.

**Where you used this before:** the CNN kernel section. Multiplying kernel numbers by patch numbers and adding is a dot product. A matrix with 3 COLUMNs behaves like 3 kernels looking at the same list.

### Your practice problem and the fix

y = [1, 5], M has 2 ROWs and 2 COLUMNs:

```
M =  2  0
     1  3
```

- You read the COLUMNs correctly: [2,1] and [0,3].
- The slip: you multiplied within each COLUMN (2×1, 0×3) and got [2,0], which is just M's top ROW. y never appeared.
- The rule: the **list's** numbers pair with the **COLUMN's** numbers.

You fixed it with code you typed yourself in `Matrix_Refresher_One.py`:

```python
y = [1, 5]
col1 = [2, 1]
col2 = [0, 3]

result_column1 = y[0] * col1[0] + y[1] * col1[1]
result_column2 = y[0] * col2[0] + y[1] * col2[1]
print(result_column1)
print(result_column2)
```

You predicted 7 before running. Real output: **7** and **15**, so the answer is **[7, 15]**.

**Also noted:** W has 2 ROWs and 3 COLUMNs (shape (2,3)). You first read it as "2 columns and three rows". ROWs come first in the shape.

---

## 5. Where Q, K and V come from

A real word starts with ONE list, its embedding (you know embeddings from the RNN arc). Three matrices turn it into three lists.

EXAMPLE ONLY: embedding e = [3, 1].

| Matrix | Its COLUMNs | Full lines | Result |
|---|---|---|---|
| Q-MATRIX | [1,0] and [2,1] | 3×1 + 1×0 = 3, 3×2 + 1×1 = 7 | QUERY = [3, 7] |
| K-MATRIX | [2,1] and [0,1] | 3×2 + 1×1 = 7, 3×0 + 1×1 = 1 | KEY = [7, 1] |
| V-MATRIX | [0,3] and [1,1] | 3×0 + 1×3 = 3, 3×1 + 1×1 = 4 | VALUE = [3, 4] |

Same e, three different lists, because each matrix has different numbers inside. Formally the three matrices are **W_Q, W_K, W_V**, the learned projection matrices.

**The naming collision, settled:**

- **MATRIX NUMBERS** = the stored numbers inside W_Q, W_K, W_V. They start random, and gradient descent plus the optimizer step nudges them (like the MLP weights you trained).
- **Attention WEIGHT** (0.8668, 0.1173, 0.0159) = a computed output of softmax. It is NOT stored.

**Your answer:** the MATRIX NUMBERS are nudged by the optimizer. Correct.
**The fix to your reason:** you said softmax makes the WEIGHTs add to 1, so there is no reason to nudge them. True, but not the reason. The real reason is that the WEIGHT is recomputed from the QUERY and KEY on every pass, so nothing is stored to nudge. The MATRIX NUMBERS change, which changes the QUERY and KEY, which changes the WEIGHT indirectly.

| Formal phrase | Plain meaning | Example |
|---|---|---|
| learnable parameters | stored numbers the optimizer nudges | MATRIX NUMBERS in W_Q, W_K, W_V |
| activations computed in the forward pass | numbers calculated fresh each time | the WEIGHT 0.8668 |

---

## 6. Slips to watch (not gaps, just habits)

- Pair the list's numbers with the COLUMN's numbers, never within one COLUMN.
- Shape is ROWs first, then COLUMNs.
- A WEIGHT is between 0 and 1. As a percentage: 0.9933 = 99.33%.
- One RAW SCORE becomes ONE WEIGHT (singular).
- "Pointing at the piece in words" did not fix the matrix slip. Code you typed did. When words stall, switch to code.

---

## 7. Next stream (Day 157)

1. Quick recap, ROW/COLUMN check, QUERY / KEY / VALUE refresher (analogies fade overnight, one refresh brings them back).
2. Type the Q/K/V matrices in code with real numbers, predict first.
3. `torch.stack` (never worked with it, taught from scratch) and the full attention chain in one file.
4. Multi-head attention, introduced by the hole it fills.

**Remaining in Self-Attention:** Q/K/V in code, multi-head. After that: positional encoding, encoder-decoder, modern improvements, the paper (off-stream), Dataset class gap-fill, then Project 3.
