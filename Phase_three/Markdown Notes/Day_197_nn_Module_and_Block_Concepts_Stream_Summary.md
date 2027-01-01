# Day 197 Stream Summary: nn.Module, super().__init__(), and the Block's two lists

**Series:** AI Engineering for 365 Days
**Where:** Phase 3 → Project 3 (generate) → Step 4 (one block in code) → **Part E** (the Block as an `nn.Module` class)
**Date:** 2026-11-27
**Trigger:** "SENSEII, I'm live!!" accepted on the first try.

---

## 1. Where the project stands

| | Status |
|---|---|
| Project 3 | 7 steps: **3 CLOSED, 4 remaining** (Steps 4, 5, 6, 7) |
| Step 4 (one block in code) | 5 parts (A to E). A, B, C, D **CLOSED**. **Part E in progress** |
| Part E, idea 1: `nn.Module` + `forward` | CLOSED |
| Part E, idea 2: `super().__init__()` | CLOSED at exposure level (understood, can't explain it in his own words yet) |
| Part E, idea 3: tools built once in `__init__`, stored on `self`, used in `forward` | CLOSED (gist right) |
| Part E, idea 4: the Block as two lists | Taught. **Check pending** (not answered, tired stop) |
| Part E, the program | NOT started. Next stream, in **fix-it mode** (see section 9) |

---

## 2. Opening recap (word 1 of the masked attention chain, Day 196)

| Line of code | Out |
|---|---|
| `raw = q @ k.T` | [7, 3, 4] |
| `scaled = raw / (d_k ** 0.5)` (d_k = 2, divisor 1.4142) | [4.9497, 2.1213, 2.8284] |
| mask (the word after gets -inf) | [4.9497, 2.1213, -inf] |
| `weights = torch.softmax(masked, dim=-1)` | [0.9442, 0.0558, 0] |
| `result = weights @ v` | [4.8326, 1.2790] |

Check: 0.9442 × 5 + 0.0558 × 2 = 4.8326.

---

## 3. Idea 1: `nn.Module` and `forward`

He answered "I have not" to "have you seen `nn.Module`?", so it was taught from a tiny example.

`nn.ReLU()`, `nn.LayerNorm(2)` and `nn.Linear(2, 3)` are all built from one shared blueprint called **`nn.Module`**. Now he can build his own tool from the same blueprint.

```python
import torch
import torch.nn as nn

class Tripler(nn.Module):
    def forward(self, x):
        return x * 3

tool = Tripler()
print(tool(torch.tensor([4.0, 10.0])))
```

Output: `tensor([12., 30.])`

| Piece | Plain meaning |
|---|---|
| `class Tripler(nn.Module):` | start from the nn.Module blueprint, then add my own stuff (inheritance) |
| `def forward(self, x):` | `forward` = what the tool does |
| `tool(...)` | calling the object like a function automatically runs `forward` |

**For chat:** nn.Module = the blueprint for your own tool, and `forward` = what the tool does when you call it.

### His answers

| Question | His answer | Verdict |
|---|---|---|
| `tool(torch.tensor([5.0, 20.0]))`: which line runs, what prints? | "forward runs; x * 3 = 20.0 * 3 = 60.0" | Part 1 CORRECT. Part 2: rule right, **data slip**. `x` is the WHOLE tensor, so the answer is `tensor([15., 60.])`. Same slip as `** 2` on a list. |
| `tool(torch.tensor([2.0, 7.0, 1.0]))` | [6.0, 21.0, 3.0] | CORRECT (skipped the `tensor(...)` wrapper, cosmetic) |

**TEST:** `x` is whatever you passed in, the whole tensor. Math with a plain number acts on EVERY spot, and shape in = shape out.

**Formal phrasing:** "An `nn.Module` is the base class for neural network components; a subclass defines its computation in `forward`, and calling the instance invokes `forward`."

| Formal words | What he built |
|---|---|
| base class | the `nn.Module` in the parentheses |
| subclass | `Tripler` |
| defines its computation in `forward` | `return x * 3` |
| calling the instance invokes `forward` | `tool(...)` runs `forward` |

---

## 4. Idea 2: `super().__init__()`

He had used it almost a year ago and asked for it from scratch.

**The problem it solves:** when a child class writes its own `__init__`, it REPLACES the parent's setup. The parent's setup never runs unless you ask. `super().__init__()` asks.

```python
class Parent:
    def __init__(self):
        self.box = 33          # the parent's setup

class Child(Parent):
    def __init__(self):
        super().__init__()     # run the parent's setup first
        self.mine = 18         # my own setup

c = Child()
print(c.box, c.mine)           # 33 18
```

| Order | What runs | `box` exists? | `mine` exists? |
|---|---|---|---|
| 1 | `Child()` is called, Child's `__init__` starts | no | no |
| 2 | `super().__init__()` runs **Parent's** `__init__` | yes, 33 | no |
| 3 | `self.mine = 18` | yes, 33 | yes, 18 |

Delete the `super()` line and `print(c.box)` crashes: `AttributeError: 'Child' object has no attribute 'box'`.

| Piece | Plain meaning |
|---|---|
| `super()` | the parent class (the blueprint in the parentheses) |
| `.__init__()` | run its setup |
| empty `()` | nothing goes inside, `self` is passed automatically |
| first line of `__init__` | the parent's setup finishes BEFORE you add your own things |

**For chat:** `super().__init__()` = run the parent's setup first, then add my own.

### His side question: "what does nn.Module's `__init__` actually do, and what lets it store things?"

There is no special method borrowed. It runs the parent's `__init__`, the same method name as his own.

1. **The "space" is plain Python dictionaries**, created empty. A simplified view of what `nn.Module.__init__` does:
   ```python
   self._modules = {}
   self._parameters = {}
   ```
   (The real one creates a few more internal containers. These two are the ones that matter here.)
2. **What files the tool:** every `self.name = value` line secretly calls a dunder method named `__setattr__`. `nn.Module` defines its own `__setattr__`, and `Mixer` gets it free from `class Mixer(nn.Module)`. In simplified words: "is this value a tool? Then write it into `_modules` under that name."

| Order | What runs | The `_modules` dictionary |
|---|---|---|
| 1 | `Mixer()` called, Mixer's `__init__` starts | does not exist yet |
| 2 | `super().__init__()` runs nn.Module's `__init__` | `{}` (empty) |
| 3 | `self.layer = nn.Linear(4, 2)`, nn.Module's `__setattr__` catches it | `{"layer": the Linear tool}` |
| 4 | later, `forward` runs `self.layer(x)` | finds the tool in the dictionary and calls it |

**Why deleting the super line breaks:** at step 3 there is no `_modules` to write into, so PyTorch stops with `cannot assign module before Module.__init__() call`.

**Why it matters later:** in Step 6 the nudge step asks the model for every learnable number. PyTorch walks `_modules`, tool by tool, and each tool holds its own grid and bias. No filing means nothing to nudge.

**Formal phrasing:** "`super().__init__()` runs `nn.Module`'s initializer, which creates the dictionaries that track submodules and parameters. Each tool assigned to `self` is registered in them."

**His verdict on himself:** "I understand it now, but not well enough to explain it. Let's move on, and I will tell you during the syntax work if I need it explained." Honored: exposure-level close. The line comes back as the first line of the Block's `__init__`.

---

## 5. His method change (new standing rules, announced Day 197)

1. **Concepts FIRST.** He types nothing until the concepts land.
2. **No more "here is a chunk of code, type it."** For programs he wants to:
   - write the program himself from plain-language instructions, OR
   - **fix a broken program** (syntax or logic), because "if I can fix it, I understand it."
3. **No time wasted on unnecessary syntax.** Imports, print lines and boilerplate come pre-written.
4. If he cannot write or fix a piece, he says so ("show me") and SENSEII shows just that piece. No penalty.
5. "I understand but can't explain it yet" = close the concept and move on. He tells SENSEII during the syntax work if something needs explaining.

(SENSEII slip, owned: a `Shifter` writing task was assigned before the concepts. It was withdrawn and never typed.)

---

## 6. Idea 3: build the tool once in `__init__`, store it on `self`, use it in `forward`

```python
class Mixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(4, 2)

    def forward(self, x):
        return self.layer(x)

tool = Mixer()
print(tool(torch.tensor([1.0, 2.0, 3.0, 4.0])).shape)   # torch.Size([2])
```

Word [4] goes in, [2] comes out. The numbers inside are random, so the shape is what gets checked.

| Where | Which line | When it runs |
|---|---|---|
| `__init__` | `self.layer = nn.Linear(4, 2)` | ONCE, when `Mixer()` is built |
| `forward` | `return self.layer(x)` | EVERY time `tool(...)` is called |

**Why `self.layer` and not `layer`?** A plain variable inside `__init__` is thrown away when `__init__` ends. `self.layer` stays with the object, so `forward` can reach it. (Same pattern as his ShiftDataset: `self.all_ids` stored in `__init__`, used in `__getitem__`.)

**For chat:** build the tools once in `__init__`, store them on `self`, use them in `forward`.

### His answer

| Question | His answer | Verdict |
|---|---|---|
| Why does `forward` write `self.layer` and not `layer`? | "self lets us manipulate the instances for a variable we created in the class" | Gist RIGHT (self keeps it with the object). Missing step: a plain variable dies when `__init__` ends. |
| Called 100 times, how many times is `nn.Linear(4, 2)` created? | not answered (side question took over) | Told plainly: **once**, in `__init__`. Calling `tool(x)` only USES it. |

---

## 7. Idea 4: the Block is two lists

**List 1: built once in `__init__`, stored on `self`** (8 tools; Block with d_model 2 is the suggestion)

| Tool | Count | Holds learnable numbers? |
|---|---|---|
| `nn.Linear` for Q, K, V (in Part D he typed q, k, v by hand; in the Block they come from the word line times a learnable grid) | 3 | yes: grid + bias |
| `nn.Linear` for the feed-forward | 2 | yes: grid + bias |
| `nn.ReLU()` | 1 | **no** |
| `nn.LayerNorm(2)` | 2 | yes: multiply list + add list |

**List 2: runs in order in `forward`, following ONE word line**

| Order | What happens | Numbers |
|---|---|---|
| 1 | masked attention (his Part D chain) | appear when the program runs |
| 2 | add back | appear when the program runs |
| 3 | layer norm (tool 1) | appear when the program runs |
| 4 | feed-forward: Linear → ReLU → Linear | [5,2] → [5,12] |
| 5 | add back | [5,2] + [5,12] = [10,14] |
| 6 | layer norm (tool 2) | [10,14] → [-1,1] |

Rows 4 to 6 reuse his Part A and B numbers. One word line in, one word line out, at every row.

**For chat:** `__init__` builds the tools once, and `forward` runs them in a fixed order on each word.

### His answer to "which tools hold learnable numbers, which one does not?"

He said: feed-forward yes, linear yes, **layer norm does NOT**.

**Verdict:** the Linears are right (free note: "the feed-forward" is not a separate tool, it IS two Linears with a ReLU between, so it was counted twice). **Layer norm is WRONG.** The tool that holds nothing is **`nn.ReLU()`**.

His instinct was half right. Everything up to the divide is computed from the word, with nothing learnable:

| Step on [10,14] | Numbers | Learnable? |
|---|---|---|
| mean | 12 | no |
| centered | [-2, 2] | no |
| spread | 2 | no |
| divide | [-1, 1] | no |
| × multiply list, + add list | start at [1,1] and [0,0], so [-1,1] stays [-1,1] | **YES** |

That is why his real run printed `[-1.0000, 1.0000]`: the two lists start at "change nothing". EXAMPLE ONLY: after nudges, multiply [3,1] and add [0,2] would turn [-1,1] into [-3,3].

ReLU turns [5,-3,12] into [5,0,12] by the same fixed rule every time. It stores no list and no grid, so the nudge step has nothing to turn.

**TEST:** does the tool STORE numbers that are not computed from the word it is handed? Linear: yes. Layer norm: yes. ReLU: no.

**Count:** 5 Linear + 2 LayerNorm = **7 of the 8 tools** hold learnable numbers. Only ReLU holds none.

**Formal phrasing:** "Linear layers have learnable weights and biases; layer normalization has a learnable gain and bias; ReLU is parameter-free."

| Formal words | In the Block |
|---|---|
| gain | the multiply list |
| bias (layer norm) | the add list |
| parameter-free | nothing stored |

### Check posed, NOT answered (tired stop), re-post next stream

1. A layer norm's multiply list is [2, 3] and its add list is [1, 0]. The normalized word going in is [-1, 1]. What comes out? (Answer: [-1×2+1, 1×3+0] = **[-1, 3]**.)
2. In one sentence, why does ReLU have nothing for the nudge step to change? ("I do not know" is fine.)

---

## 8. Reusable TESTs from today

| Test | Use |
|---|---|
| `x` is the whole tensor you passed in; a plain-number operation acts on EVERY spot; shape in = shape out | `forward` with `x * 3` |
| A plain variable in `__init__` dies when `__init__` ends; `self.name` lives as long as the object | why `self.layer` |
| Without `super().__init__()` the dictionaries don't exist, so storing a tool fails | the first line of every `nn.Module` `__init__` |
| Does the tool STORE numbers that are not computed from the word it is handed? | learnable or not |
| Block in = one word line, out = one word line (input [3,2] → output [3,2]) | checking the Block's shape |

---

## 9. Next stream (suggestion, his answers decide)

1. Re-post the two idea 4 check questions fresh. If they land, idea 4 is CLOSED, and so is the concept part of Part E.
2. **The Part E program in FIX-IT mode:** a `Block` class with a few planted bugs (syntax and logic). Imports and print lines come pre-written. He reads, traces and fixes. He sends the fixed code AND real output, then explains what happens inside with his own numbers. Hints on request, and "show me" is always allowed.
3. Part E closes when the Block runs and a [3,2] input gives a [3,2] output.

---

## 10. Everything on this stream was hand-invented

Toy numbers, plain-Python examples, and code written from scratch. Nothing copied from the 2017 paper or any other source. No credentials or private files appeared on screen.
