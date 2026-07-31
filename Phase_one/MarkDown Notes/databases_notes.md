# Databases — PostgreSQL & SQL Fundamentals Notes

**Day 50 checkpoint — CRUD complete**
Covers: `CREATE TABLE`, `INSERT`, `SELECT`/`WHERE`, `UPDATE`, `DELETE`

---

## Core Concepts

**Database** — the highest-level container. Think of it like an apartment building. Everything else lives inside it.

**Schema** — an organizational folder inside a database. `public` exists by default in every new database unless you create others.

**Table** — the actual rows and columns of data. Lives *inside* a database — not a standalone file like a CSV.

**SQL** — a standalone language, distinct from Python or Bash. You're not writing Python that talks to a database; you're speaking a different language directly to the database program (PostgreSQL).

**psql** — PostgreSQL's command-line client. `psql -U postgres` logs in as the default superuser.

---

## Connecting & Navigating

```sql
\l              -- list all databases
\c dbname       -- switch active connection to dbname
\dt             -- list all tables in the CURRENTLY connected database
```

`\l` is database-level, `\dt` is table-level — one level down.

**Important:** PostgreSQL runs as a persistent Windows background service, so your *data* survives across terminal sessions, VS Code restarts, and reboots. But the *psql connection itself* does NOT persist — you must reconnect (`psql -U postgres` → `\c ai_engineering`) at the start of every single session, every time.

**Prompt tells you your state:**
- `PS C:\...>` — this is PowerShell, not psql.
- `ai_engineering=#` — you're connected and psql is ready for a new statement.
- `ai_engineering-#` or `ai_engineering(#` — psql is still waiting on more input for a multi-line statement, not yet executed.

---

## CREATE — Building Structure

```sql
CREATE DATABASE dbname;

CREATE TABLE table_name (
    col1 TYPE,
    col2 TYPE
);
```

- Column name always comes before its type.
- Columns are comma-separated, wrapped in parentheses.
- Statement ends in a semicolon.

```sql
DROP TABLE table_name;
```

Deletes a table entirely — structure included, not just the data inside it.

"**Relation**" is PostgreSQL's internal term for "table" — you'll see it in error messages, e.g. `relation "students" already exists`.

---

## INSERT — Adding Rows

```sql
INSERT INTO table_name (col1, col2) VALUES (val1, val2);
```

- Column order must match value order.
- Text values use single quotes (`'Marcus'`), numeric values don't (`20`).

---

## SELECT & WHERE — Reading Data

```sql
SELECT * FROM table_name;
SELECT * FROM table_name WHERE age = 20;
```

- `=` is comparison in SQL, **not** assignment. There is no `==` in SQL — ever.
- A `WHERE` clause that matches zero rows returns an honest empty result: `(0 rows)`, headers still shown. This is **not** an error, and it is **not** the same as Python's `None`. SQL has no error state for "nothing matched" — only a truthful count.

### Comparison Operators

```sql
>   <   >=   <=
```

Work identically to Python — same symbols, same meaning. No `==` confusion, because SQL only ever uses `=`.

**Watch the trap:** strict `<` and `>` have no "equal-to escape hatch." `age < 20` will *not* return a row where age is exactly 20 — you need `<=` for that. This one is easy to reason wrong under pressure; slow down on it.

### AND / OR

```sql
SELECT * FROM students WHERE age > 15 AND age < 25;
SELECT * FROM students WHERE age < 18 OR age > 24;
```

- `AND` requires **every** condition to be true.
- `OR` requires only **one** condition to be true.
- SQL does **not** support chained/shorthand comparisons. `15 < age < 25` is invalid — every condition must be spelled out in full as its own `column operator value` piece, joined by `AND`/`OR`.

---

## UPDATE — Changing Existing Rows

```sql
UPDATE table_name SET column_name = new_value WHERE condition;
```

Four parts, in order: `UPDATE`, `SET`, the new value, `WHERE`.

**This is the first real danger point in SQL.** `WHERE` is not optional safety — it is the *only* thing limiting which rows change.

- Omit `WHERE` on `UPDATE` → every row in the table silently gets the new value. No error, no warning, no confirmation prompt.
- This is a different danger profile than a missing `WHERE` on `SELECT` (harmless — just shows everything) or `DROP TABLE` (instantly visible and total).
- UPDATE's danger is quieter: it can *look* like it worked correctly while being wrong for a reason other than intent — a "wrong scope" mistake. The row is still there afterward, just holding the wrong value.

---

## DELETE — Removing Rows

```sql
DELETE FROM table_name WHERE condition;
```

Three parts: `DELETE FROM`, table name, `WHERE`.

**This is the point of no return.** Unlike `UPDATE`, which leaves a wrong-but-visible row behind for you to fix, `DELETE` leaves nothing. The row doesn't exist anymore — full stop.

- Omit `WHERE` on `DELETE` → every row in the table is permanently removed. The table structure survives; the data does not. `SELECT * FROM table_name;` afterward returns `(0 rows)` — not because your filter was narrow, but because there's nothing left to filter.
- Same "no equal-to escape hatch," "no undo," always-write-WHERE-first discipline as `UPDATE`, but with a higher cost of getting it wrong.

**Confirmation pattern:** after running `DELETE`, PostgreSQL reports how many rows were affected (e.g. `DELETE 1`) — same pattern as `UPDATE 1`. Always verify with a `SELECT *` immediately after to confirm the result matches your prediction.

---

## CRUD — The Big Picture

You've now used all four core data-changing verbs:

| Verb   | Does                          |
|--------|-------------------------------|
| Create | `INSERT INTO`                 |
| Read   | `SELECT`                      |
| Update | `UPDATE`                      |
| Delete | `DELETE`                      |

This is CRUD — the pattern nearly every database-backed application is built on. Every agentic system later in the roadmap (memory storage, tool logging, conversation history) will lean on exactly these four verbs underneath.

---

## Golden Rules to Never Forget

1. **`=` is comparison, never assignment.** There is no `==` in SQL.
2. **Zero rows returned is not an error.** It's an honest, truthful result.
3. **`WHERE` is not optional on `UPDATE` or `DELETE`.** It is the only thing limiting scope. Predict what should happen *before* running either command.
4. **Reconnect every session.** `psql -U postgres` → `\c ai_engineering` → `\dt` should be the first three commands of every single session, before touching anything else.
