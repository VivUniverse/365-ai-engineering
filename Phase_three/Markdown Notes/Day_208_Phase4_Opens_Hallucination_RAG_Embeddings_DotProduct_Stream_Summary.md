# Day 208 — Phase 4 Opens: Hallucination, the RAG Fix, Text Embeddings, the Dot Product

**Stream:** Phase 4 (RAG Architect), Day 208 of 365. Stopped after about 1 hour 20 minutes of streaming.

## Snapshot

| Item | Status |
|---|---|
| Project 3 (generate) | CLOSED (Day 207) |
| Phase 3 | COMPLETE |
| Phase 4 RAG Architect | OPENED today |
| Phase 4 Category 1 (why a model hallucinates + the RAG fix) | CLOSED |
| Phase 4 Category 2 (text embeddings + similarity) | IN PROGRESS: embeddings and the dot product closed, cosine similarity left |
| Remaining | 17 categories + Project 4 (1 category closed out of 18) |
| GitHub push of Phase 2, Phase 3, Project 3 | NOT done during the stream; moved to right after the stream |

## 1. Opener and recap (Project 3, numbers with sources)

| Piece | Numbers (source) |
|---|---|
| Word list | 9 words: the, cat, sleeps, dog, runs, frog, jumps, bird, sings (IDs 0 to 8) |
| `nn.Embedding` table | [9,4] = 9 lines (one per word) x 4 numbers (d_model) |
| Learnable numbers | TinyWriter(9,4,3) = 295 |
| Loss | 2.5260 to 0.6956, floor 0.6931 (4 of 8 quizzes are a 4-way tie: -ln 0.25 = 1.3863; the other 4 are certain; (1.3863 + 0) / 2 = 0.6931) |
| Generating | [0] to [0,7] to [0,7,8] = "the bird sings" (greedy argmax, same every run) |

## 2. The Git detour (what we found, then parked)

You wanted Phase 2 and Phase 3 on GitHub (only Phase 1 was there). The read-only commands showed:

| Command | Finding |
|---|---|
| `git status` | `C++/`, `Phase_two/`, `Project 3/` are untracked (git has never saved them) |
| `git show --name-only --oneline HEAD` | the newest commit `05b56e5` touched only `.gitignore`; `HEAD`, `origin/main` and `origin/HEAD` all point at it, so it is already on GitHub |
| `findstr /s /i /m "password secret api_key ghp_" ...` | 16 file names matched (file names only, `/m` keeps the lines off screen): 9 in `Markdown Notes\`, 4 in `Phase_one\MarkDown Notes\`, 3 in `Phase_one\python_files\` (`engine_and_connecting.py`, `session.py`, `web_scraper.py`) |

- A match means the word appears in the file, not that a secret is there. The 3 Python files connect to PostgreSQL, so they are the ones to check for a real password.
- `Phase_three` never showed as untracked: it is either already tracked or hidden by `.gitignore`. Unknown until `git ls-files` / `git check-ignore` is run.
- Git steps left (all done AFTER the stream, every terminal command shown for approval first): (1) look at the 3 Python files off-screen, (2) narrower check on the 13 notes, (3) list every file that would go up, (4) decide whether `C++` stays out (it has its own public repos), (5) `add`, `commit`, `push`.
- Lesson: this housekeeping used about 20 minutes of fresh stream time. Do secrets and git work off-stream.

## 3. Phase 4 plan (my suggestion, built from the roadmap)

| Topic group | Categories | Count |
|---|---|---|
| Vector Databases | 1 the problem retrieval solves; 2 text embeddings + similarity; 3 HNSW (fast nearest-neighbor search); 4 pick ONE database, hands-on | 4 |
| Chunking Strategies | fixed-size; recursive character splitting; semantic + hierarchy-aware | 3 |
| Hybrid Search & Reranking | dense vs BM25; combining both; reranking | 3 |
| GraphRAG | knowledge graph (Neo4j); graph traversal + LLM; when to use it | 3 |
| RAG Evaluation | RAGAS; TruLens; automated eval pipeline | 3 |
| Multi-modal RAG (add-on) | images alongside text; vision-language models as retrievers | 2 |

Project 4 (500-page PDF research assistant) gets its steps planned when we reach it. Safety note: nothing needs an API key until we choose a database; local and free first; keys live in a `.env` file kept off screen; every library, dataset and model gets its licence checked first.

## 4. Category 1 (CLOSED): the problem and the fix

**You said "new" to both RAG and hallucination, so both were taught from scratch.**

**Hallucination** (plain label: the model states something made-up or wrong, in a confident voice).

- Demo from your own TinyWriter: round 0 has input [0] = "the", and the next word is a 4-way tie (about 0.25 each for cat, dog, frog, bird; 4 = the 4 training sentences). The model still picked bird and carried on, with no sign it was a guess.
- Why: softmax shares always add to 1, and the word list has no spot meaning "I don't know", so the model always answers.
- Real models: everything they know sits in learnable numbers that freeze after training. A fact missing from training (or after training ended) gets no warning, just a smooth confident sentence.

**TEST (reusable):** a model gets a fact from only 2 places, its frozen numbers or its input list. If the fact is in neither, the answer is a guess in a confident voice.

**The fix = put the fact in the input list.** Three moves (example: invented Orion Cafe notes, not run):

| Move | Plain label | Formal word |
|---|---|---|
| 1 | look up the right stored text | **Retrieval** |
| 2 | add it to what the model reads (glue it in front of the question) | **Augmented** |
| 3 | the model writes the answer | **Generation** |

Together: **RAG = Retrieval-Augmented Generation.**

| Formal phrasing | Mapped word by word |
|---|---|
| "The model generates its answer from retrieved, source-backed text added to its prompt." | retrieved = Move 1; source-backed = a real stored note; added to its prompt = Move 2; generates = Move 3 |

**Your answers (Pine Library example, notes A = opens 9 am, B = late fees, C = study room holds 6 people):**

- Question "How many people fit in the study room?": retrieval picks Note C; the input list is Note C glued in front of the question. RIGHT.
- If Note C was never stored: the model hallucinates, a confident wrong answer. RIGHT.

**Your side question: how does the model reason its way to Note C?** It does not. In RAG a separate step does the picking, with math on lists of numbers. Also: retrieval always returns the closest note, even when no note really fits. That is the same "always an answer" trap as softmax, and Project 4's "never hallucinates" goal is built around it.

Word note: a stored text is a **note**. A **node** is a dot in a graph (GraphRAG, later).

## 5. Category 2 (IN PROGRESS)

### Idea 1 (CLOSED): a whole text as numbers

**Problem:** exact-word matching breaks. "How many people fit in the study room?" and "What is the capacity of the study room?" mean the same, but "capacity" is in no note.

**Embedding** (plain label: one list of numbers that stands for the MEANING of a piece of text).

Invented example, d_model 2: the, cat, sleeps = [1,3], [3,5], [5,1]. Average of the first numbers (1+3+5)/3 = 3; average of the second numbers (3+5+1)/3 = 3. Sentence embedding = [3,3], ONE line whatever the word count.

```python
word_lines = torch.tensor([[1., 3.], [3., 5.], [5., 1.]])  # [3,2] = 3 words x 2 numbers (invented)
sentence_list = word_lines.mean(dim=0)  # squash the LINES together, keep the numbers per line
print(sentence_list)                    # tensor([3., 3.])  shape [2]
```

| Formal phrasing | Mapped word by word |
|---|---|
| "A text embedding is a fixed-length, dense vector that represents the semantic meaning of a piece of text." | fixed-length = same count of numbers every time; dense = every spot holds a real number; vector = ONE line of numbers; semantic = about meaning, not exact words |

**Your answers:** 5 notes x 4 numbers per note gives shape [5,4], and ONE line = ONE note's whole meaning (your wording slip "lines multiplied by lines" was fixed by yourself: shape = lines x numbers per line). A 14-word 6th note still comes out as 4 numbers because the model fixes the length. What grows with more notes is the NUMBER of lines. This fixes your Day 148 half-right answer.

### Idea 2 (IN PROGRESS): measuring "similar" with the dot product

**Dot product** (plain label: multiply two lists spot by spot, then add everything up). Same math as your RAW SCORE (the match number) between a QUERY and a KEY in attention.

Invented example: question q = [2,1]; A = [0,3], B = [1,0], C = [3,2]. Match numbers: A = 0 + 3 = 3, B = 2 + 0 = 2, C = 6 + 2 = 8. The biggest is C, so retrieval picks C.

```python
q = torch.tensor([2., 1.])                              # the question's list, shape [2]
notes = torch.tensor([[0., 3.], [1., 0.], [3., 2.]])    # [3,2] = 3 notes x 2 numbers
match = notes @ q       # dot product of every note's line with q -> [3, 2, 8]
best = match.argmax()   # SPOT of the biggest match number -> 2 (spots count from 0)
```

| Formal phrasing | Mapped word by word |
|---|---|
| "Retrieval ranks the stored vectors by their similarity score to the query vector and returns the top one." | ranks = order biggest to smallest; stored vectors = the note lists; similarity score = the match number; query vector = the question's list; top = argmax |

**Your answer on fresh numbers:** q = [1,2], X = [4,0], Y = [1,3] gives X = 1x4 + 2x0 = 4 and Y = 1x1 + 2x3 = 7, so retrieval picks Y. RIGHT. Missing part given: Y is spot 1, counting from 0.

**Left in Category 2:** the raw match number has one flaw with long lists; the fix is **cosine similarity**. First thing next stream (after asking whether you know it).

## 6. Your teaching-method rules from today

- **Reappearing topics (new standing rule):** do NOT assume you know a topic that comes back, especially Transformers or anything that was foggy. Give a quick reteach as if you never worked with it. Skip it only when you say "I understand it, move on", and then only for that topic and only that stream. (This replaces the Day 175 rule.)
- Answering "new" is always fine: the problem comes first, then the plain label, then a small example with real numbers, then the formal term.

## 7. Status and what is next

- Closed today: Phase 4 Category 1, embeddings, and the dot product as a match number.
- Next stream: quick reteach of the dot product, then cosine similarity (Category 2 closes), then Category 3 (HNSW) and Category 4 (pick one vector database).
- Still parked from earlier streams: the cold checks (TinyWriter(10,8,6) shapes, `nn.Linear` bias count, which Block tools hold learnable numbers, broadcasting on new shapes, softmax `dim`) and the other parked files and traces.
