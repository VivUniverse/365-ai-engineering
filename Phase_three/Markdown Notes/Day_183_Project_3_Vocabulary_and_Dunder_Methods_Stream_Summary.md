# Day 183 Stream Summary: Dunder Methods Closed, Project 3 Started (Vocabulary)

**Series:** AI Engineering for 365 Days | **Phase:** 3 (Deep Learning) | **Day:** 183 of 365
**Categories covered:** Datasets (dunder methods), Project 3 kickoff, why transformers beat RNNs, Project 3 Step 1 (toy text and vocabulary)

---

## 1. Dunder methods: CLOSED

Typed and ran `Dunder_Practice_One.py`.

```python
class Gradebook:
    def __init__(self):
        self.scores = [60, 81, 99, 74]

    def __len__(self):
        return len(self.scores)

    def __getitem__(self, i):
        return self.scores[i]

book = Gradebook()
print(len(book))
print(book[1])
print(book[3])
```

| Item | Result |
|---|---|
| Prediction (written before running) | 4, 81, 74 |
| Real output | 4, 81, 74 (exact match) |

**What Python secretly calls:**

| You type | Python calls | Result here |
|---|---|---|
| `len(book)` | `book.__len__()` | 4 |
| `book[1]` | `book.__getitem__(1)` | 81 |
| `book[3]` | `book.__getitem__(3)` | 74 |

The index starts at 0.

**Comment check.** One label slip: `# Create instances` sat on the attribute line. That line creates an instance ATTRIBUTE. The instance itself is created at `book = Gradebook()`. The other comments were right.

**Formal phrasing:** *"`__len__` returns the number of samples in the dataset; `__getitem__` returns the sample at a given index."*

| Formal words | Your code |
|---|---|
| returns the number of samples | `len(self.scores)` gave 4 |
| in the dataset | the `book` object |
| returns the sample | `self.scores[i]` |
| at a given index | `i`, starting at 0 (`book[1]` gave 81) |

**Why a DataLoader needs them** (Day 146 loader: 6 items, batch size 2):

| The DataLoader needs | Asks the dataset | Result |
|---|---|---|
| How many batches? | `len(dataset)` calls `__len__` | 6 / 2 = 3 batches |
| Which items per batch? | `dataset[i]` calls `__getitem__` | shuffle off: [0,1], [2,3], [4,5]; shuffle on, e.g. [3,0], [5,1], [2,4] |

---

## 2. Project 3 choice: GENERATE

Roadmap Project 3: build a basic transformer from scratch in PyTorch that translates simple sentences OR generates short text.

| | Translate | Generate |
|---|---|---|
| Parts used | encoder (reader) + decoder (writer) + cross-attention | decoder only (the writer alone) |
| Real-world link | the transformer's first job (2017 paper) | GPT-style and Llama-style models; Phase 5 fine-tunes Llama 3 or Mistral; Phases 4 and 6 sit on top of generators |

**Decision: GENERATE** (all data hand-invented, so copyright-free). The reader and cross-attention drop out for this project.

---

## 3. Why a transformer? (trophy sentence)

*The trophy didn't fit in the suitcase because it was too big.*

| | RNN/LSTM | Attention |
|---|---|---|
| Problem 1, distance ("it" is word 9, "trophy" is word 2) | 7 hand-offs; toy 0.1 per hand-off gives 0.1^7 = 0.0000001 | 1 direct look (one RAW SCORE) |
| Problem 2, waiting (12 words) | 12 rounds in a row | the 12 x 12 = 144 table in 1 round |

**Side question answered:** attention does MORE total arithmetic (144 numbers), and that is fine. Speed is counted in rounds done one after another, not in how many numbers get computed.

**Reusable TEST:** does number B need number A's answer first? Yes means it waits in line (RNN). No means it can run at the same time (the attention table).

**Formal phrasing:** *"Self-attention connects any two positions in a constant number of operations and processes all positions in parallel, whereas recurrence needs a number of sequential steps that grows with the distance."*

| Formal words | Your numbers |
|---|---|
| any two positions | "it" (word 9) and "trophy" (word 2) |
| a constant number of operations | 1 look |
| all positions in parallel | all 144 numbers in one round |
| recurrence | RNN |
| sequential steps that grow with the distance | 7 hand-offs |

Your own-words answer covered the waiting half correctly. The distance half (problem 1) was skipped; one cold check on it is pending.

---

## 4. Project 3 step list (generate): 7 steps

| # | Step | Earlier work that reappears |
|---|---|---|
| 1 | Toy text and vocabulary (the numbered word list) | word numbers into `nn.Embedding` (RNN arc) |
| 2 | Dataset class: input words and the same text shifted by one word | dunder methods (today), DataLoader (Day 146) |
| 3 | Embedding + positional encoding | position list, Days 167-174 |
| 4 | ONE block in code: masked attention, add the input back + layer norm, feed-forward, add back + layer norm | attention, residual, feed-forward, layer norm |
| 5 | Stack the blocks + an output layer that scores every word | softmax |
| 6 | Training loop: forward, loss, backward, optimizer step | MLP and RNN loops |
| 7 | Generate text one word at a time and check it | writer (decoder), KV caching idea |

**Count: 0 of 7 steps closed.** Step 1 is in progress (Parts A and B closed, Part C code pending).

---

## 5. Step 1: Toy text and vocabulary

### Part A: words to numbers (CLOSED)

You said you did not know what a vocabulary or a token is, so it was taught from zero.

- **Vocabulary** = the numbered word list (each DIFFERENT word listed once).
- **ID** = a word's number in it (starts at 0).
- **Token** = one piece of text the model reads (here, 1 token = 1 word).

Check on a new text: *a bee hums / a fox buzzes* gives a=0, bee=1, hums=2, fox=3, buzzes=4. Your answers: buzzes has ID 4, and the vocabulary has 5 entries. Both right.

**Reusable TEST:** vocabulary size = the number of DIFFERENT words, not the total (6 words in total, 5 different, so 5 entries).

**Formal phrasing:** *"A vocabulary maps each unique token to a unique integer ID."*

### Part B: encode and decode (CLOSED)

The real Project 3 text (hand-invented): *the cat sleeps / the dog runs / the frog jumps / the bird sings*

| ID | Word |
|---|---|
| 0 | the |
| 1 | cat |
| 2 | sleeps |
| 3 | dog |
| 4 | runs |
| 5 | frog |
| 6 | jumps |
| 7 | bird |
| 8 | sings |

| Direction | Task | Your answer |
|---|---|---|
| Encode | "the bird runs" | [0, 7, 4] (right) |
| Decode | [0, 3, 8] | the dog sings (right) |

**Reusable TEST (round trip):** decode(encode(text)) must give the text back.

**Label note:** "encoder" in the transformer means the reader (Days 175-177). Here, "encode" is just a table lookup from words to numbers. This generator has no encoder.

**Formal phrasing:** *"Encoding maps text to a sequence of integer token IDs; decoding is the inverse mapping from IDs back to text."*

### Part C: the vocabulary in code (ASSIGNED, not typed yet)

You said you understood the program while reading it on stream, and you will type it next stream.

```python
sentences = ["the cat sleeps", "the dog runs", "the frog jumps", "the bird sings"]

vocab = {}
for sentence in sentences:
    for word in sentence.split():
        if word not in vocab:
            vocab[word] = len(vocab)

print(vocab)
print(len(vocab))

def encode(sentence):
    ids = []
    for word in sentence.split():
        ids.append(vocab[word])
    return ids

print(encode("the bird runs"))
```

File name: `Vocab_Practice_One.py` in `Phase_three/Python_files`. Run with `py Vocab_Practice_One.py`.

---

## 6. Side question: the `split` refresher

You remembered the idea: `"01/06/1885".split("/")` cuts at the `/` and throws it away. One label correction: you get a LIST of separate strings, not one string with spaces.

| Code | Result |
|---|---|
| `"01/06/1885".split("/")` | `['01', '06', '1885']` |
| `"the cat sleeps".split()` | `['the', 'cat', 'sleeps']` |

Each piece stays a string (`'01'` keeps its zero). With no argument it cuts at the spaces. Cutting text into tokens is called tokenization; ours is the simplest kind, split on spaces.

**Formal phrasing:** *"`str.split(sep)` returns a list of the substrings obtained by dividing the string at each occurrence of the separator; with no argument, it divides at whitespace."*

---

## 7. Housekeeping from today

- Your terminal is public, so the Windows user-folder path no longer needs flagging. Credentials, tokens, and secrets still do.
- All Project 3 data is hand-invented toy text, which keeps it copyright-free.

## 8. Open items for Day 184

1. Type `Vocab_Practice_One.py`; write your prediction (the `print(vocab)` dictionary, its length, and `encode("the bird runs")`) BEFORE running; send code, prediction, and real output.
2. Close Step 1, then Step 2 (Dataset class with input and shifted target).
3. Pending own-words cold checks: the trophy distance half (7 hand-offs), encode vs the ENCODER (the reader), and the Day 182 layer norm slips.
