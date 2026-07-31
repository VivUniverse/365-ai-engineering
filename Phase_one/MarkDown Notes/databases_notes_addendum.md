# Databases Notes — Addendum

*Continues from `databases_notes.md` (CRUD checkpoint, which covers `CREATE TABLE` through `DELETE`). Covers everything taught between that checkpoint and the end of Session 6 (Day 58): new data types, `ALTER TABLE`, and Constraints.*

## New Data Types

### BOOLEAN
Stores `TRUE` or `FALSE`.
```sql
is_enrolled BOOLEAN
```

### NUMERIC(precision, scale)
`precision` = total number of digits allowed. `scale` = how many of those digits come after the decimal point.
```sql
age NUMERIC(4,1)   -- up to 4 total digits, 1 after the decimal  → e.g. 20.0
gpa NUMERIC(3,2)   -- up to 3 total digits, 2 after the decimal  → e.g. 3.70
```

### DATE
Stores a calendar date, in `'YYYY-MM-DD'` format.
```sql
enrollment_date DATE
```
In SQL, this means: a value like `'2024-01-15'` is accepted — anything not shaped like a real calendar date gets rejected.

---

## ALTER TABLE

General shape:
```sql
ALTER TABLE table_name ACTION;
```

### ADD COLUMN
Adds a new column to an existing table. Every row that already exists gets `NULL` in that new column automatically.
```sql
ALTER TABLE students ADD COLUMN major VARCHAR(30);
```

### DROP COLUMN
Permanently removes a column **and every value stored in it**. Same permanence class as `DROP TABLE` — there's no undo.
```sql
ALTER TABLE students DROP COLUMN major;
```

### RENAME COLUMN
The lowest-risk of the four — only the column's *name* changes, the data underneath is untouched. Requires the word `COLUMN` so PostgreSQL knows you're renaming a column and not the table itself.
```sql
ALTER TABLE students RENAME COLUMN gpa TO grade_point_average;
```

### ALTER COLUMN ... TYPE
Changes a column's data type. "Conditionally safe" — whether it works depends entirely on what's *currently stored* in that column (e.g. shrinking a `VARCHAR` can fail if existing values are already too long). Not reliably safe, and not reliably reversible.
```sql
ALTER TABLE students ALTER COLUMN name TYPE VARCHAR(50);
```

---

## Constraints

**Core concept:** A constraint is a rule PostgreSQL automatically enforces on every `INSERT` or `UPDATE`. If the rule is broken, the *entire* statement is rejected — it's a hard stop, not a warning.

### NOT NULL
The column can never be left empty.
```sql
ALTER TABLE students ALTER COLUMN name SET NOT NULL;
```
In SQL, this means: every row that already exists gets checked once, immediately — and every future `INSERT`/`UPDATE` gets checked against this rule going forward, not just this one time.

### UNIQUE
No duplicate values allowed in the column — **except** `NULL`. `NULL` never equals even another `NULL`, because `NULL` means "unknown," not "empty." So a `UNIQUE` column can still hold unlimited `NULL`s.
```sql
ALTER TABLE students ADD CONSTRAINT students_email_unique UNIQUE (email);
```
Naming rule: constraints are **named objects you invent** — not an invisible flag PostgreSQL attaches to a column on its own. Convention: `tablename_columnname_constrainttype` (e.g. `students_email_unique`).

Statement-by-statement rule: each `INSERT`/`UPDATE` is checked against the table's *current* state at that exact instant — not against a whole batch of statements together. An earlier successful `UPDATE` can create the exact condition that makes a *later* `UPDATE` fail, even if the two statements look nearly identical.

### PRIMARY KEY
Combines `NOT NULL` + `UNIQUE`, and marks the column as the row's official identifier.
```sql
ALTER TABLE students ADD CONSTRAINT students_pkey PRIMARY KEY (name);
```
Important nuance: `PRIMARY KEY` **independently re-checks both conditions from scratch** — it doesn't trust or reference any `NOT NULL`/`UNIQUE` constraint the column might already have. It re-verifies everything itself, every time, regardless of history.

### CHECK
A custom logical condition you write yourself (e.g. `age > 0`). Fundamentally different from the other three: the *rule itself* is something you author, not a fixed built-in behavior.
```sql
ALTER TABLE students ADD CONSTRAINT students_age_check CHECK (age > 0);
```
Error shape: violating `CHECK` shows the **entire hypothetical row** in the error's `DETAIL` line, since a `CHECK` condition could reference any combination of columns. This is different from `NOT NULL`/`UNIQUE` errors, which are more targeted and just name the specific column/value involved.

---

## Current `students` table (as of end of Session 6)
```sql
CREATE TABLE students (
    name VARCHAR(30) NOT NULL PRIMARY KEY,
    age NUMERIC(4,1) CHECK (age > 0),
    is_enrolled BOOLEAN,
    gpa NUMERIC(3,2),
    enrollment_date DATE,
    email VARCHAR(30) UNIQUE
);
```

| name | age | is_enrolled | gpa | enrollment_date | email |
|---|---|---|---|---|---|
| Marcus | 20.0 | TRUE | 3.70 | 2024-01-15 | test@test.com |
| Priya | 18.0 | TRUE | 3.85 | 2024-08-20 | NULL |
| Devon | 25.0 | FALSE | 2.90 | 2023-09-03 | NULL |

*Next up: rebuilding the `courses` table, then Joins + `FOREIGN KEY` taught together.*
