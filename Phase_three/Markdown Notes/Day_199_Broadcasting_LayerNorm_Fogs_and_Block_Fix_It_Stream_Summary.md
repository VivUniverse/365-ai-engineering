# Day 199 — Broadcasting, the Layer Norm Fogs, and the Block Fix-It Program

**Series:** AI Engineering for 365 Days
**Where we were:** Phase 3 → Project 3 (generate) → Step 4 → Part E (the Block as an `nn.Module` class)

## Result at a glance

| Piece | Status |
|---|---|
| Open check: `nn.Embedding(16,5)` with IDs of shape [4,3] | answered RIGHT (table [16,5], lookup [4,3,5]) |
| Fog 1: embedding LOOKUP shape | CLOSED |
| Fog 2: broadcasting | CLOSED (exposure level) |
| Fog 3: layer norm's learnable multiply and add lists | CLOSED |
| Fog 4: `nn.LayerNorm(n)`, n = LAST number of the shape | CLOSED |
| Fog 5: the Block's 8 tools + forward order | CLOSED |
| The Block fix-it program (`Block_Fix_It_Step4.py`) | FIXED, all 7 spots |
| **STEP 4** | **CLOSED** |

**Project 3 count: 7 steps, 4 closed, 3 remaining (Steps 5, 6, 7).**

He noted that Project 3 has taken 17 days. The plan was tightened: each fog closes as soon as ONE answer shows the logic is right.

---

## 1. Open check (Day 198 leftover)

`nn.Embedding(16,5)`, IDs of shape [4,3].
- TABLE shape: **[16,5]**. LOOKUP shape: **[4,3,5]**.
- Rule that held: **shape of the IDs passed + [d_model] at the end.**

## 2. Fog 2 — Broadcasting

**First try (did not land):** words [2,2,3] + position block [2,3], a 4-row table, the right-end rule and a crash case in one message. He said he almost had it and asked for a dumber version.

**What landed: the teacher's bonus sheet.**

| student | marks | bonus sheet (the SAME one) | new marks |
|---|---|---|---|
| Ana | [5,6,7] | [2,0,1] | [7,6,8] |
| Ben | [8,9,10] | [2,0,1] | [10,9,11] |

- ONE small sheet is reused on every copy of the bigger tensor. No loop is written.
- **The small tensor is exactly the shape of ONE "student".** The big tensor is that shape with "how many students" added in front: [3] → [2,3]; [2,3] → [2,2,3].

**The TEST:** does the small tensor's shape equal the END of the big tensor's shape (compare from the RIGHT)?

| big tensor | small tensor | end of the big shape | works? |
|---|---|---|---|
| [2,2,3] | [2,3] | [2,3] | YES |
| [2,3] | [3] | [3] | YES |
| [2,3] | [4] | [3] | NO, error |

**Why it matters:** one position block is reused on every sentence, with no loop. This is why one Block serves every sentence.

**Formal phrasing:** *"Broadcasting aligns two tensors' shapes from the trailing dimension, and the smaller tensor is virtually repeated along the missing leading dimensions."*

| formal words | his words |
|---|---|
| aligns from the trailing dimension | compare from the RIGHT END |
| the smaller tensor | the bonus sheet / position block |
| missing leading dimensions | the extra "how many students" in front |
| virtually repeated | reused on every student, no real copies |

He asked whether this is all he is expected to know: **yes, for Project 3.** The full PyTorch rules also let a spot with a 1 stretch; the code never uses it, so it was skipped. The optional [3,4,5] check was skipped.

## 3. Fog 3 — Layer norm's learnable multiply and add lists

Layer norm on the word line **[10,14]**:

| step | what it does | numbers | computed fresh or stored? |
|---|---|---|---|
| 1. mean | average of the line | 12 | fresh, from THIS word |
| 2. centered | line minus mean | [-2, 2] | fresh |
| 3. spread | how far the numbers sit from the average | 2 | fresh |
| 4. divide | centered ÷ spread | [-1, 1] | fresh |
| 5. multiply list | each spot times the list | start [1,1]; after the nudge step [2,3] gives [-2,3] | **STORED (learnable)** |
| 6. add list | each spot plus the list | start [0,0]; after the nudge step [1,0] gives [-1,3] | **STORED (learnable)** |

- Steps 1-4 are computed fresh for each word. Steps 5-6 are two lists of d_model numbers the layer KEEPS and reuses on every word line. The nudge step changes them.
- **He asked:** do I have to compute these six steps? **No.** `norm_layer = nn.LayerNorm(2)` creates the tool once; `norm_layer(added)` runs all six steps.
- **The TEST for "learnable":** does the tool STORE numbers that were not computed from the word?

## 4. Fog 4 — `nn.LayerNorm(n)`

n = the **LAST number of the shape** (d_model), NOT the number of words.

| shape | goes in the brackets |
|---|---|
| [5,4] | 4 |
| [2,3,6] | 6 |
| [8,3] (his answer) | **3** |
| [4,7,10] (his answer) | **10** |

**Formal phrasing:** *"LayerNorm normalizes over the trailing (feature) dimension, so its size is d_model."*

## 5. Fog 5 — The Block's 8 tools and the forward order

Order on a [3,2] tensor (d_model 2, feed-forward width 3). Each OUT is the next IN:

| # | step in `forward` | tool from `__init__` | shape in → out |
|---|---|---|---|
| 1 | masked attention | Q, K, V (3 `nn.Linear`) | [3,2] → [3,2] |
| 2 | add back (residual) | none, plain `+` | [3,2] → [3,2] |
| 3 | layer norm | `nn.LayerNorm(2)` | [3,2] → [3,2] |
| 4 | feed-forward, first multiply | `nn.Linear(2,3)` | [3,2] → [3,3] |
| 5 | ReLU | `nn.ReLU()` | [3,3] → [3,3] |
| 6 | feed-forward, second multiply | `nn.Linear(3,2)` | [3,3] → [3,2] |
| 7 | add back (residual) | none, plain `+` | [3,2] → [3,2] |
| 8 | layer norm | `nn.LayerNorm(2)` | [3,2] → [3,2] |

**The 8 TOOLS** (3 + 2 `nn.Linear`, 1 `nn.ReLU()`, 2 `nn.LayerNorm`) and the numbers each stores:

| tool | how many | numbers stored in each | learnable? |
|---|---|---|---|
| Q, K, V: `nn.Linear(2,2)` | 3 | grid 4 + bias 2 = 6 | YES |
| feed-forward `nn.Linear(2,3)` / `nn.Linear(3,2)` | 2 | 6 + 3 = 9 / 6 + 2 = 8 | YES |
| `nn.ReLU()` | 1 | 0 | **NO** |
| `nn.LayerNorm(2)` | 2 | multiply list 2 + add list 2 = 4 | YES |

**7 of 8 tools are learnable; ReLU is the only one that stores nothing.**

**What he got right:** ReLU holds nothing; the two feed-forward multiplies are learnable.
**Corrections to remember:**
1. **Layer norm IS learnable** (the Day 197 slip came back). The mean, spread and divide are fresh; the multiply and add lists are stored.
2. **The add-backs are not tools.** They are a plain `+` and store nothing.
3. **Masked attention** is built from Q, K, V, which are three `nn.Linear`, so it is learnable. The mask (`torch.tril`) is fixed and stores nothing.

He said that was all that was foggy and moved on, so the extra check was skipped.

---

## 6. The Block fix-it program (`Block_Fix_It_Step4.py`)

**His request:** a broken program that has all the syntax in it, with lines in a jumbled order or incomplete, because "if I can fix a broken or shuffled syntax, I would understand the concept". The first version (3 planted bugs, lines in order) was replaced by one with **3 shuffled spots, 3 blanks and 1 quiet spot**.

| spot | what was wrong | his fix |
|---|---|---|
| `super().__init__()` | last line of `__init__` | moved to the FIRST line |
| `q`, `k`, `v` | `raw = q @ k.T` ran before `q` and `k` existed | created all three first |
| `ff_out` | `added_two` used `ff_out` before it was created | `ff_out` moved above |
| `norm_one` blank | `nn.LayerNorm(____)` | `d_model` |
| `norm_two` blank | `nn.LayerNorm(____)` | **needed a "show me"**: `d_model` (he first used `hidden`, then said "a shape of 1") |
| `masked_fill` blank | `____` | `float('-inf')` |
| the quiet spot | `softmax` read `scaled`, so the `-inf` scores were built and thrown away | first tried `dim=0` (wrong, row sums [0.8396, 1.9119, 0.2485]), then fixed it: `softmax(masked, dim=-1)` |

**He fixed 5 of 7 alone** (all the shuffled-order spots and two blanks). He honestly reported "I did not fix the issue" when his `dim=0` attempt failed.

**Final fixed code:**

```python
import torch
import torch.nn as nn

torch.manual_seed(42)


class Block(nn.Module):
    def __init__(self, d_model, hidden):
        super().__init__()
        self.d_model = d_model
        self.q_tool = nn.Linear(d_model, d_model)
        self.k_tool = nn.Linear(d_model, d_model)
        self.v_tool = nn.Linear(d_model, d_model)
        self.ff_one = nn.Linear(d_model, hidden)
        self.relu = nn.ReLU()
        self.ff_two = nn.Linear(hidden, d_model)
        self.norm_one = nn.LayerNorm(d_model)
        self.norm_two = nn.LayerNorm(d_model)

    def forward(self, x):
        q = self.q_tool(x)
        v = self.v_tool(x)
        k = self.k_tool(x)
        raw = q @ k.T
        scaled = raw / (self.d_model ** 0.5)

        mask = torch.tril(torch.ones(3, 3))
        hide = mask == 0
        masked = scaled.masked_fill(hide, float('-inf'))
        weights = torch.softmax(masked, dim=-1)
        print("weights row sums:", weights.sum(dim=-1))
        print("weights:", weights)
        attended = weights @ v

        added_one = x + attended
        normed_one = self.norm_one(added_one)

        ff_out = self.ff_two(self.relu(self.ff_one(normed_one)))

        added_two = normed_one + ff_out
        return self.norm_two(added_two)


x = torch.tensor([[5.0, 2.0], [1.0, 3.0], [4.0, 0.0]])
block = Block(2, 3)
out = block(x)
print("in shape: ", x.shape)
print("out shape:", out.shape)
print("out:", out)
```

**The output of this last version was not pasted**, so it was closed from reading the code. The expected output: row 1 of `weights` exactly [1, 0, 0], the top-right corner 0, every row sum 1, and shapes [3,2] → [3,2].

**Why `d_model` and `hidden` both exist:**

| tool | numbers in ONE word's line IN → OUT | names in the brackets |
|---|---|---|
| q, k, v tools | 2 → 2 | `d_model`, `d_model` |
| `ff_one` | 2 → 3 | `d_model`, `hidden` |
| `ff_two` | 3 → 2 | `hidden`, `d_model` |
| `norm_one`, `norm_two` | 2 | `d_model` |

**The TEST:** the outside of the Block works on a word line of d_model numbers, so every LayerNorm gets `d_model`. `hidden` is only the middle of the feed-forward.

**The softmax dim lesson, on his own numbers:**
- `dim=-1`: each LINE adds to 1, so the row sums are [1, 1, 1]. Correct.
- `dim=0`: each COLUMN adds to 1 (column 0: 0.0846 + 0.8953 + 0.0201 = 1.0). Wrong for attention.

**Detectors for a quiet bug:** each row sum must be 1 AND the numbers above the diagonal must be 0. Row sums alone cannot catch a missing mask.

**Formal phrasing of the Block:** *"A transformer decoder block is a subclass of nn.Module: `__init__` constructs the learnable layers, and `forward` applies masked self-attention, a residual connection and layer normalization, then a feed-forward network, another residual connection and another layer normalization."*

## 7. His questions this stream

- **Will I eventually figure out these fixes by seeing more programs, and will the series use this kind of program again?** Yes. Every PyTorch model has the same shape: `__init__` builds the tools, `forward` runs them. Step 5 stacks this Block, Steps 6-7 build around it, and later phases (Hugging Face models) use the same pattern. The skill is reading and checking code, not typing it from memory.
- **I could not fix the `norm_two` syntax, so is my logic weak?** No. The missed spot needs **name tracing**: knowing what number each NAME in the brackets holds. That grows with repetition. He fixed the shuffled-order spots, which IS logic.
- **Is exposure level enough for the rest?** Yes. The one rule that must be solid is "every LayerNorm gets d_model".

## 8. Things to keep

- **Name-tracing check:** for each name in a bracket, ask which variable holds the number and where it came from.
- **Order check for shuffled lines:** was every name on the right side created on a line ABOVE it?
- **Quiet-bug check:** a name that is created but never read afterwards (here `masked`) means the work was thrown away.
- **Learnable check:** does the tool STORE numbers not computed from the word? (7 of 8 in the Block.)

## 9. Next

**Day 200 — Step 5:** stack the Blocks + the output layer that scores every word in the vocabulary. Earlier work that reappears: the Block, `nn.Linear`, softmax. The first question for Day 200 (unanswered, he stopped exhausted): has he seen `nn.ModuleList` or `nn.Sequential`?

**Project 3 count: 7 steps, 4 closed, 3 remaining.**
