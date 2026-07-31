# Pandas — Reference Notes

**Module status:** Complete (16 questions across 8 topics)
**Environment:** Pandas 3.0.3, NumPy 2.5.0, openpyxl
**Project folder:** `365-AI-ENGINEERING/pandas/`

---

## Core Concepts

- `import pandas as pd` — universal convention.
- A **DataFrame** is a table: rows and columns.
- A **Series** is a single column.
- Every row gets an index automatically assigned by Pandas, starting at 0.
- **Attributes** have no parentheses: `.shape`, `.columns`, `.dtypes`.
- **Methods** have parentheses: `.head()`, `.tail()`.

---

## Topic 1 — Creating & Exploring DataFrames

| Syntax | What it does |
|---|---|
| `pd.DataFrame(data)` | Builds a DataFrame from a dictionary of data |
| `.head(n)` / `.tail(n)` | Shows the first/last `n` rows |
| `.shape` | Returns (rows, columns) as a tuple |
| `.columns` | Returns the column names |
| `.dtypes` | Returns the data type of each column |

- `int64` is NumPy's integer type.

---

## Topic 2 — Selecting & Filtering

| Syntax | What it does |
|---|---|
| `df["col"]` | Selects a single column, returns a **Series** |
| `df[["col1", "col2"]]` | Selects multiple columns, returns a **DataFrame** |
| `df.iloc[n]` | Selects a row by integer position |
| `df.iloc[start:stop]` | Slices rows by position (stop is **exclusive**) |
| `df.iloc[row, col]` | Row position first, column position second (comma-separated) |
| `df[df["col"] > value]` | Filters rows using a boolean mask |
| `df[(cond1) & (cond2)]` | Combines conditions with AND |
| `df[(cond1) \| (cond2)]` | Combines conditions with OR |

- A **boolean mask** is a Series of True/False values, one per row.
- Putting a mask inside `df[...]` filters the DataFrame.
- The original DataFrame is always left untouched.
- `and`/`or` keywords break inside Pandas filters — use `&` and `|` instead.
- **Every condition in a combined filter must be wrapped in its own parentheses.**
- AND always returns equal or fewer rows than OR.

---

## Topic 3 — Cleaning Data

| Syntax | What it does |
|---|---|
| `df.isnull()` | Returns True/False per cell for missing values |
| `df.isnull().sum()` | Counts missing values per column |
| `df.dropna()` | Removes any row with **any** missing value → new DataFrame |
| `df["col"].fillna(value)` | Fills NaN with a chosen value |
| `df[df.duplicated()]` | Returns True for repeat rows |
| `df.drop_duplicates()` | Removes duplicate rows → new DataFrame |
| `df["col"].astype(type)` | Converts a column's type (int, float, str, bool) |

- **NaN** = Not a Number.
- `None` in a Python dict becomes `NaN` when Pandas loads it.
- A column with both integers and NaN gets promoted to `float` entirely.
- Converting to `bool`: `0` becomes `False`, any non-zero becomes `True`.

---

## Topic 4 — Adding & Modifying Columns

| Syntax | What it does |
|---|---|
| `df["new_col"] = df["col1"] + df["col2"]` | Adds a new column from a calculation |
| `df["col"] += value` | Shorthand modification on an existing column |

- Column assignment modifies `df` directly — no new variable needed.

---

## Topic 5 — Sorting & Grouping

| Syntax | What it does |
|---|---|
| `df.sort_values("col", ascending=False)` | Sorts by a column → new DataFrame, must assign |
| `df.groupby("col")["col2"].mean()` | Splits into groups, runs a calculation per group |

- Sorting is **ascending by default**.
- **O(n log n)** is the time complexity of sorting — the `log n` comes from repeatedly halving the data.
- `log` is the opposite of exponentiation: `log₂(8) = 3` means halving 8 three times reaches 1.
- `groupby()` splits a DataFrame into groups by column value, then runs a calculation per group (`.mean()`, `.sum()`, `.count()` are common).

---

## Topic 6 — Merging & Joining

| Syntax | What it does |
|---|---|
| `pd.merge(df1, df2, on="shared_column")` | Combines two DataFrames on a shared column |
| `pd.merge(df1, df2, on="shared_column", how="left/right/inner/outer")` | Controls which rows survive the merge |

- `pd.merge()` is **O(n + m)** since both DataFrames get scanned.
- Four join types:
  - **inner** — only matches
  - **left** — all of the left DataFrame
  - **right** — all of the right DataFrame
  - **outer** — everything from both
- Unmatched rows in a join become `NaN`.

---

## Topic 7 — Reading & Writing Files

| Syntax | What it does |
|---|---|
| `pd.read_csv("file.csv")` | Reads a CSV into a DataFrame — O(n) |
| `df.to_csv("file.csv", index=False)` | Writes a DataFrame to CSV; `index=False` prevents row numbers being written as an extra column |
| `pd.read_excel("file.xlsx")` | Reads an Excel file into a DataFrame |
| `df.to_excel("file.xlsx", index=False)` | Writes a DataFrame to an Excel file |
| `open("file.csv", "w")` + `f.write()` | Manually writes a CSV — each `.write()` call is one row |

- **CSV** = Comma-Separated Values — plain text, one row per line, values separated by commas.
- No spaces after commas when writing CSVs manually, or values get read as strings instead of NaN.
- **openpyxl** is a separate library Pandas needs to read/write Excel files — never imported directly, just needs to be installed.

---

## Topic 8 — Aggregations & Summary Statistics

| Syntax | What it does |
|---|---|
| `df.describe()` | Computes count, mean, std, min, max, percentiles for every numeric column |
| `df["col"].agg(["mean", "max", "min"])` | Runs multiple aggregations on one column in a single call |
| `df.groupby("col").agg(...)` | Runs multiple aggregations per group |

---

## Recurring Issues Log (for self-awareness, not judgment)

- Describing `.select()`/column operations as working on "rows" instead of "columns"
- Docstring errors (wrong complexity values, formatting)
- Typos in function/file names
- Running code before showing it for review
- Using comma instead of colon in `iloc` slicing
- Forgetting to pass data into `pd.DataFrame()`
- Spaces after commas in manually written CSVs

---

*Notes generated after full module completion, per standing notes rule.*
