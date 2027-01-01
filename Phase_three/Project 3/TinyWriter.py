import torch
import torch.nn as nn

class Block(nn.Module):
    def __init__(self, d_model, hidden):
        super().__init__()
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.ff1 = nn.Linear(d_model, hidden)
        self.relu = nn.ReLU()
        self.ff2 = nn.Linear(hidden, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        d_k = q.shape[-1]
        raw = q @ k.T
        scaled = raw / (d_k ** 0.5)
        mask = torch.tril(torch.ones(x.shape[0], x.shape[0]))
        hide = mask == 0
        masked = scaled.masked_fill(hide, float('-inf'))
        weights = torch.softmax(masked, dim=-1)
        attended = weights @ v
        x = self.norm1(x + attended)
        fed = self.ff2(self.relu(self.ff1(x)))
        x = self.norm2(x + fed)

        return x

class TinyWriter(nn.Module):
    def __init__(self, vocab_size, d_model, hidden):
        super().__init__()
        self.embeddings = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([Block(d_model, hidden), Block(d_model, hidden)])
        self.output_layer = nn.Linear(d_model, vocab_size)

    def forward(self, ids, position_list):
        x = self.embeddings(ids)
        # print(f"x's after lookup: {x}")
        x = x + position_list
        # print(f"x's shape after position list: {x.shape}")
        # print(f"x after position list: {x}")
        for block in self.blocks:
            x = block(x)
            # print(f"x's shape after block: {x.shape}")
            # print(f"x after block: {x}")
        scores = self.output_layer(x)
        # print(f"Score's shape: {scores.shape}")
        # print(f"Score: {scores}")

        return scores


torch.manual_seed(42)

# 1. DATA: four sentences as IDs (the cat sleeps / the dog runs / the frog jumps / the bird sings)
sentences = [[0, 1, 2], [0, 3, 4], [0, 5, 6], [0, 7, 8]]

# 2. POSITION LIST for 2 spots, d_model 4 (the shifted input has 2 spots, not 3)
position_list = torch.tensor([[0.0, 1.0, 0.0, 1.0],
                              [0.8415, 0.5403, 0.0100, 1.0000]])

# 3. BUILD EACH TOOL ONCE
model = TinyWriter(9, 4, 3)                                # the writer: vocab 9, d_model 4, hidden 3
loss_fn = nn.CrossEntropyLoss()                            # the error tool: RAW scores + target IDs in, ONE number out
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)    # the nudge tool; parameters() = the list of every learnable number

# numel = how many numbers sit in one learnable tensor; sum adds them all up
print("learnable numbers:", sum(p.numel() for p in model.parameters()))

# 4. THE LOOP: 5 rounds
for round_number in range(1000):

    all_scores = []
    all_targets = []

    for sentence in sentences:
        ids = torch.tensor(sentence)
        input_ids = ids[:-1]                               # the shift: input
        target = ids[1:]                                   # the shift: target
        scores = model(input_ids, position_list)           # STEP 1: FORWARD (guess), [2, 9]
        all_scores.append(scores)
        all_targets.append(target)

    stacked_scores = torch.stack(all_scores)               # new dimension in front: [4, 2, 9]
    stacked_targets = torch.stack(all_targets)             # [4, 2]
    lined_scores = stacked_scores.reshape(8, 9)            # line up the quizzes: [8, 9]
    lined_targets = stacked_targets.reshape(8)             # [8]

    if round_number == 0:                                  # shapes printed once only
        print("scores :", stacked_scores.shape, "->", lined_scores.shape)
        print("targets:", stacked_targets.shape, "->", lined_targets.shape)

    loss = loss_fn(lined_scores, lined_targets)            # STEP 2: LOSS (error)
    optimizer.zero_grad()                                  # clear the old gradients first
    loss.backward()                                        # STEP 3: BACKWARD (gradient)
    optimizer.step()                                       # STEP 4: OPTIMIZER STEP (nudge)

    if round_number % 100 == 0:                            # print only every 100th round
        print("round", round_number, "loss", loss.item())     # .item() = one-number tensor -> plain number

# ---------- PART A: THE WORD LIST IN CODE ----------

# the numbered word list, written as two dictionaries
word_to_id = {"the": 0, "cat": 1, "sleeps": 2, "dog": 3, "runs": 4,
              "frog": 5, "jumps": 6, "bird": 7, "sings": 8}   # word in -> number out
id_to_word = {0: "the", 1: "cat", 2: "sleeps", 3: "dog", 4: "runs",
              5: "frog", 6: "jumps", 7: "bird", 8: "sings"}   # number in -> word out

def encode(text):                          # the lookup: words -> numbers
    ids = []                               # an empty list to collect the numbers
    for word in text.split():              # split = cut the text into a list of words
        ids.append(word_to_id[word])       # append = add to the end; ask word_to_id with the word
    return ids

def decode(ids):                           # the lookup: numbers -> words
    words = []                             # an empty list to collect the words
    for number in ids:
        words.append(id_to_word[number])   # ask id_to_word with the number
    return " ".join(words)                  # join = glue the words into one text, a space between each

# ROUND-TRIP TEST (round trip = encode, then decode: you should land back on the text you started with)
print(encode("the frog jumps"))
print(decode([0, 1, 2]))
print(decode(encode("the bird sings")) == "the bird sings")


# ---------- PART B: THE GENERATING LOOP ----------

generated = torch.tensor([0])                    # the start list: ONE word, "the" (ID 0)

with torch.no_grad():                            # setup: stop taking notes; undone when the indent ends
    for round_number in range(2):                # 2 rounds: 1 word -> 2 words -> 3 words
        rows = position_list[:len(generated)]    # the cut: one position row per word in the list
        scores = model(generated, rows)          # the guess step ONLY: no loss, no target
        print("round", round_number, "| list going IN:", generated.tolist(), "| scores shape:", scores.shape)
        new_id = scores[-1].argmax().item()      # LAST line = the quiz about the newest word; argmax = spot of the biggest score
        print("   picked ID:", new_id, "->", id_to_word[new_id])
        generated = torch.cat([generated, torch.tensor([new_id])])   # glue the new ID onto the end of the list

print("final list:", generated.tolist())
print("text:", decode(generated.tolist()))
