# Polars — Reference Notes

**Module status:** Complete (6 of 6 topics)
**Environment:** Windows PC, `py` (not `python`) in PowerShell, `$env:PYTHONIOENCODING="utf-8"` per session
**Project folder:** `365-AI-ENGINEERING/polars/`

---

## Core Concepts

- `import polars as pl` — same role as `import pandas as pd`.
- Polars and Pandas share the same core DataFrame concept (a table of rows and columns) but are different libraries under the hood: **Polars is Rust-based and multi-threaded by default; Pandas is not.**
- Familiarity with Pandas does not mean syntax transfers automatically — every method still gets taught from zero.
- Polars' printed table output uses Unicode box-drawing characters, which can trigger `UnicodeEncodeError` on Windows terminals using `cp1252`. Fix: `$env:PYTHONIOENCODING="utf-8"` once per terminal session (does not persist across sessions).
- Module-level docstrings must have **zero leading whitespace** on every line — flush left at column 0 (proven via a real `IndentationError`).

---

## Topic 1 — Creating & Exploring DataFrames

- `pl.DataFrame(data)` builds a DataFrame — taught as a dictionary of column-name-to-list.
  - Also accepts a list of row-dictionaries (works, but not the taught structure — flag any deviation).

---

## Topic 2 — Selecting & Filtering

| Syntax | What it does |
|---|---|
| `df["col"]` | Single-column selection — identical to Pandas |
| `.select(["col1", "col2"])` | Multi-column selection — dedicated method taking a list of strings |
| `pl.col("column_name")` | Builds a column expression/reference — not a Series or DataFrame on its own |
| `.filter(condition)` | Returns a new filtered DataFrame — original untouched |

- Combining conditions inside `.filter()` uses `&` and `|`, **each condition wrapped in its own parentheses.**
- The combination must happen **inside a single `.filter()` call** — calling `.filter()` twice and combining two resulting DataFrames afterward throws `TypeError: unsupported operand type(s) for &: 'DataFrame' and 'DataFrame'`.
- **Operator precedence trap:** Python's `&` binds tighter than `>`, so `pl.col("a") > 3 & pl.col("b") > 70000` (no parentheses) tries to combine `3` and `pl.col("b")` first — fails silently, no error, and may even coincidentally produce correct-looking output. Correct pattern, always: `(comparison_one) & (comparison_two)`.
- Matching output between two versions of a filter doesn't prove correct logic unless the test data actually contains a case that would diverge between a buggy and fixed version.

---

## Topic 3 — Lazy Evaluation

| Syntax | What it does |
|---|---|
| `pl.scan_csv("file.csv")` | Returns a **LazyFrame** — a plan, not data. Does not read the file into memory immediately. |
| `.filter()` / `.select()` on a LazyFrame | Adds a step to the plan; returns another LazyFrame. Executes nothing. |
| Printing a LazyFrame directly | Shows a "naive plan" description (FILTER, SCAN, ESTIMATED ROWS) — not real data |
| `.collect()` | Triggers execution of the entire plan at once. **Returns a real DataFrame** — the object type itself changes at this line. |

- A LazyFrame is a plan describing what to do; `.collect()` executes it and the object stops being a LazyFrame entirely — it becomes a DataFrame.
- Long chains of `.filter()`/`.select()` on a LazyFrame touch zero data until `.collect()` runs.

---

## Topic 4 — Expressions

| Syntax | What it does |
|---|---|
| `pl.col("column_name")` alone | A complete, valid, **unexecuted** expression — a reference/instruction, not real data |
| `pl.col("col") * 1.10` | Builds a bigger expression describing a transformation — still unexecuted |
| `.alias("new_name")` | Chains onto the expression itself (same parentheses/chain as the math) — renames what the expression will produce. Does **not** attach to `.select()`. |
| `.select(expression)` | **Executes** the expression, returns a brand-new, separate DataFrame — does not modify or "display" the original |
| `pl.col("a") + pl.col("b")` | Combines two independent, pre-existing real columns into one new expression |

- The number of columns in a `.select()` result equals the number of expressions passed in — one expression in, one column out.
- Polars cannot fabricate a column that doesn't already exist in the source file — both referenced columns must genuinely be present in the data.

---

## Topic 5 — GroupBy & Aggregations

| Syntax | What it does |
|---|---|
| `df.group_by("column")` | Splits the DataFrame into buckets, one per unique value in that column. The **entire row** goes into its bucket, not just the grouped column. Calculates nothing on its own — returns a `GroupBy` object. |
| `.agg(pl.col("col").mean())` | Runs a calculation **once per bucket**, across all buckets — not on a single chosen bucket. Requires an actual expression (e.g. `pl.col("salary").mean()`) — a bare string like `"salary"` has no instruction attached and won't work. |

- Number of rows in the aggregated result = number of unique values in the grouped column, not the number of rows in the original file.
- A surprising aggregate value (e.g. one department's average looking unusually high) should prompt checking the *source data* before assuming the code is broken — small sample sizes can produce genuinely correct but skewed results.

---

## Topic 6 — Reading & Writing Files

| Syntax | What it does |
|---|---|
| `pl.read_csv("file.csv")` | Reads a CSV directly into a real DataFrame in memory — **eager**, no LazyFrame, no `.collect()` needed |
| `df.write_csv("file.csv")` | Saves a DataFrame from memory to disk as an actual CSV file |

- `read_csv()` moves data **disk → memory**; the DataFrame exists temporarily, only while the program runs.
- `write_csv()` moves data **memory → disk**; the file persists after the program finishes.
- Contrast with `pl.scan_csv()` (Topic 3): `scan_csv()` builds a plan and reads nothing yet; `read_csv()` reads the real data immediately.
- A filtered result containing fewer rows than expected isn't automatically a bug — check the actual source file's row count and values before assuming something's broken.

---

## Recurring Issues Log (for self-awareness, not judgment)

- **Terminal-command rule violations** — showing code/commands already run instead of before running (recurring across nearly every topic; requires active ongoing vigilance)
- Skipping the prediction step before writing code
- `.alias()` placement errors (attaching to `.select()` instead of the expression)
- Misattributing errors (e.g. file-not-found) to the wrong cause before checking the obvious first
- Docstrings needing multiple revision passes for conceptual precision (not just wording)
- Carrying a teaching analogy's own wording into formal docstrings instead of translating to real terminology
- Saying "rows" when the correct word is "columns"

---

*Notes generated after full module completion, per standing notes rule.*
