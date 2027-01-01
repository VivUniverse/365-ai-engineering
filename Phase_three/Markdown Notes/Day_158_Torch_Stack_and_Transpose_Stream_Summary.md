# Day 158: torch.stack and the Transpose Setup (Stream Summary)

**Series:** AI Engineering for 365 Days
**Category:** Phase 3 → The Transformer Architecture → Self-Attention → the full chain for ALL words
**Status at stream end:** Stopped tired by request (a tired stop is not a gap). Next stream: Day 159.

---

## What we did, in order

### 1. Opening
- Opened with the exact trigger phrase "SENSEII, I'm live!!".
- Stream-safety flag given first: the terminal prompt and every traceback show the Windows user-folder path (OneDrive Desktop location). Your call whether that is public.
- One-breath recap: `dim` picks the GROUP (dim=0 COLUMN, dim=1 ROW); dot product = multiply matching spots, add up = RAW SCORE; chain: RAW SCORE → e^ → divide by the SUM → WEIGHT → × VALUE → CONTRIBUTION → add up = NEW VALUE; QUERY asks, KEY is matched, VALUE is handed over.

### 2. List × matrix check on NEW numbers: CLEAN, cold, first try
- List `[3, 4]` × matrix with ROW 1 = `[5, 2]`, ROW 2 = `[1, 6]`.
- You wrote the COLUMNs yourself: `[5, 1]` and `[2, 6]`.
- You paired the list with each COLUMN: 15 + 4 and 6 + 24, giving **`[19, 30]`**. Syntax `List @ Matrix` correct.
- This was the pairing slip that repeated three times on Day 157. It is now clean cold on new numbers.
- Free note: you wrote the products already multiplied (15 + 4) instead of "3 × 5 + 4 × 1". Every number was traceable, so no extra round. You sent code and hand math; the real printed output was not sent for this one.

### 3. torch.stack (taught from scratch, problem first)
- You had never worked with it. My first message named the tool before showing the problem, and you said you did not understand. Rebuilt from the problem.
- **The problem:** three students, each a loose list `[homework, exam]`. Any PyTorch operation takes ONE tensor, so three loose lists give the operation nothing to grab.
- **The fix:** `torch.stack([a, b, c])` builds ONE table, each list lying flat as a ROW.
- **Two syntax rules:** the loose lists go inside square brackets (`torch.stack([a, b, c])`, not `torch.stack(a, b, c)`), and all lists must be the same length.
- **Why it matters for attention:** each word's KEY is a loose list; the chain needs every KEY in one table so one operation can reach them all.

### 4. `Stack_Practice_One.py` (typed and run by you)
```python
import torch

key_1 = torch.tensor([6, 1])
key_2 = torch.tensor([0, 5])
key_3 = torch.tensor([4, 4])

key_table = torch.stack([key_1, key_2, key_3])

print(key_table)
print(key_table.shape)
```
- Real output:
```
tensor([[6, 1],
        [0, 5],
        [4, 4]])
torch.Size([3, 2])
```
- Your table prediction ("a list of three lists, one per key") was right.
- Your shape comment first said "2 rows and 3 columns", which is swapped. After tracing it against your own terminal output you wrote "3 rows and 2 columns": correct.
- **The rule:** the first number counts ROWs = how many lists went inside the `torch.stack([...])` brackets (3 KEYs). The second counts COLUMNs = how many numbers are inside one list (2).
- **torch.stack is CLOSED.**

### 5. Step 2 opened: the RAW SCORE for every word at once (transpose)
- **The hole:** with a QUERY of 2 numbers and a `key_table` of 3 ROWs, `query @ key_table` crashes (3 ≠ 2), because list × matrix pairs the list with COLUMNs but `torch.stack` laid each KEY flat as a ROW.
- **The fix:** flip the table so ROWs become COLUMNs. That flip is called a **transpose**, written `.T` in PyTorch. Shape (3, 2) becomes (2, 3).
- **EXAMPLE ONLY (not your question):** QUERY `[1, 3]` against the table `[6,1]`, `[0,5]`, `[4,4]` gives RAW SCOREs `[9, 15, 16]`, one per KEY, in one line.
- My first explanation packed three ideas into one message and you said you did not understand. Rebuilt in three small steps. That one is on me, not you.
- Question posed, **NOT yet answered** (you stopped tired): a table with ROW 1 = `[7, 0, 2]` and ROW 2 = `[1, 6, 3]`. Type its shape in ROWs × COLUMNs words, then type the flipped table ROW by ROW with its shape.

---

## Where you stand now

| Closed | Status |
|---|---|
| List × matrix by hand (COLUMN pairing) | CLOSED, clean cold on new numbers (Day 158) |
| `torch.matmul` / `@` | CLOSED (Day 157) |
| Q/K/V in code | CLOSED (Day 157) |
| `torch.stack` | CLOSED (Day 158) |

| Still ahead | Status |
|---|---|
| Transpose (`.T`) by hand, then in code | NEXT (hand question unanswered) |
| RAW SCOREs for all words via `query @ key_table.T` | NEXT |
| Full chain for all words in one file (softmax dim=0 → × VALUEs → sum) | NEXT |
| Multi-head attention | After the chain |
| Positional encoding, encoder-decoder, modern improvements (Flash Attention, KV caching, MoE) | Ahead |
| Read the 2017 paper (off-stream, privately) | Ahead |
| Dataset class gap-fill | Ahead |
| Project 3 (basic transformer from scratch) | Ahead |

**Remaining subcategories:** the full chain (in progress), multi-head, positional encoding, encoder-decoder, modern improvements, and the paper off-stream. After those: Dataset class, then Project 3.

---

## Things to keep an eye on
- **Shape reading:** `torch.Size([3, 2])` is ROWs × COLUMNs. You swapped it once today and fixed it yourself from your own output.
- **Transpose:** introduced with an example only. Your by-hand answer on `[[7,0,2],[1,6,3]]` is the first thing next stream.
- **Why the attention WEIGHT is not nudged:** recomputed every pass from QUERY and KEY, never stored; MATRIX NUMBERS (W_Q, W_K, W_V) are what the optimizer nudges. Still to restate in your own words.
- **Stream safety:** the Windows user-folder path in your terminal prompt and tracebacks. No credentials involved so far this stretch.
- **Copyright-free rule:** everything today was hand-invented toy numbers (students, KEYs, small matrices). Nothing from the 2017 paper on screen.

## Files this stream
- `Stack_Practice_One.py` (Phase_three/Python_files): `torch.stack` of three KEYs, shape (3, 2).
- The list × matrix check (`[3, 4]` × `[[5, 2], [1, 6]]` = `[19, 30]`, code plus hand math in comments).
