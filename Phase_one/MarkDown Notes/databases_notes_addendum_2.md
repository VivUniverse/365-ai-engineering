# Databases Notes — Addendum 2 (Session 7, Day 58)

Covers everything since the last addendum: Foreign Keys, Column vs. Table
Constraints, Joins (INNER/LEFT/RIGHT), Indexes, and Transactions. This closes
out the Databases module.

---

## Foreign Keys

**Plain English:** A Foreign Key is a rule on one table that says "every
value in this column MUST already exist somewhere in another table's
column." It's a guard standing at the door of your table, checking a value
against a master list before letting it in.

**Why it matters:** Without it, nothing stops you from writing `student_name
= 'Zach'` into `courses` even if no student named Zach exists anywhere.
That's a broken link — a course pointing to a person who doesn't exist. A
Foreign Key makes that impossible.

**Syntax:**
```sql
ALTER TABLE courses
ADD CONSTRAINT courses_student_name_fkey
FOREIGN KEY (student_name) REFERENCES students (name);
```
- `courses` — the table getting the rule (the "child")
- `students` — the table being checked against (the "parent")
- The column in `courses` must match a value that exists in `students.name`

**Live test results:**
- Inserting `student_name = 'Zach'` (no such student) → **rejected**:
  `DETAIL: Key (student_name)=(Zach) is not present in table "students"`
- Inserting `student_name = 'Marcus'` (real student) → **accepted**

---

## Column Constraints vs. Table Constraints

**Plain English:** These are two ways to write the same kind of rule.

- **Column constraint** — written inline, right next to the column it
  applies to. Only works when the rule touches exactly one column.
  ```sql
  age NUMERIC(4,1) CHECK (age > 0)
  ```
- **Table constraint** — written as a separate line after all the columns,
  using `ADD CONSTRAINT`. Required any time a rule spans two or more
  columns (like a Foreign Key referencing another table).
  ```sql
  ADD CONSTRAINT courses_student_name_fkey
  FOREIGN KEY (student_name) REFERENCES students (name);
  ```

**Rule of thumb:** If the check only ever looks at one column, either style
works — inline is shorter. If it needs to reference something outside that
one column (another table, another column), it has to be a table
constraint.

---

## Joins

**Plain English:** A Join lets you pull matching rows from two separate
tables into one combined result, using a shared column to link them (in our
case, `students.name` = `courses.student_name`).

### INNER JOIN
Only returns rows where **both sides have a match**. If a student has no
course, or a course has no student, that row doesn't show up.

```sql
SELECT students.name, courses.course_name
FROM students
INNER JOIN courses ON students.name = courses.student_name;
```

### LEFT JOIN
Keeps **every row from the left table** (`students`), even if there's no
match on the right. Unmatched columns from the right table come back as
`NULL`.

```sql
SELECT students.name, courses.course_name
FROM students
LEFT JOIN courses ON students.name = courses.student_name;
```
Devon (no course) still shows up, with `course_name = NULL`.

### RIGHT JOIN
The mirror of LEFT JOIN — keeps **every row from the right table**
(`courses`), even if there's no match on the left.

```sql
SELECT students.name, courses.course_name
FROM students
RIGHT JOIN courses ON students.name = courses.student_name;
```

**Key insight from this session:** swapping which table is "left" and which
is "right" in a LEFT JOIN produces the exact same result as a RIGHT JOIN on
the original table order — same data, same shape, just a different way of
asking for it.

**Also confirmed live:** no orphaned row currently exists on the `courses`
side to demonstrate with RIGHT JOIN, because the FOREIGN KEY constraint now
makes that impossible — every row in `courses` is guaranteed to have a real
matching student.

---

## Indexes

**Plain English:** An index is a second, sorted lookup list PostgreSQL
keeps on the side for one column, so it can find rows fast without checking
every single row one by one. Think of a phone book: names are sorted so you
can jump straight to "M" instead of reading every entry from the start.

**Important distinction:** this is a *different* meaning of "index" than
Python/C++ array indexing (which is about position — `list[2]`). A database
index is about *search speed*, not position. Same word, different concept.

**Syntax:**
```sql
CREATE INDEX idx_students_email ON students (email);
```

**What it does NOT do:**
- It does not change any query results.
- It is not a column — you cannot `SELECT` it directly.
  ```sql
  SELECT idx_students_email FROM students;
  -- ERROR: column "idx_students_email" does not exist
  ```
- It's invisible in normal output; its only job is making lookups on that
  column faster behind the scenes.

---

## Transactions

**Plain English:** A transaction groups multiple SQL statements into one
all-or-nothing unit. Either everything inside it happens, or none of it
does — you can back out with `ROLLBACK` before committing.

**Not the same as Git commit.** Git commit saves a snapshot you can look
back at or undo later. SQL `COMMIT` permanently finalizes changes — there's
no history, no undo after commit.

**Syntax:**
```sql
BEGIN;
UPDATE students SET gpa = 4.00 WHERE name = 'Devon';
ROLLBACK;   -- undoes the UPDATE above, gpa goes back to what it was
```
Use `COMMIT;` instead of `ROLLBACK;` to make the change permanent.

**Without `BEGIN`, every statement auto-commits instantly** — there is no
undo. This happened live this session: an `UPDATE` on Devon's gpa was run
without `BEGIN` first, so it committed immediately and permanently. It was
caught, manually fixed with a plain `UPDATE` back to the correct value, and
the full `BEGIN` → `UPDATE` → `ROLLBACK` → `SELECT` sequence was then run
correctly, confirming Devon's gpa reverted to `2.90`.

**Visual cue:** watch the psql prompt. It changes from
`ai_engineering=#` to `ai_engineering=*#` while a transaction is open
(after `BEGIN`, before `COMMIT`/`ROLLBACK`). That asterisk is your signal
you're inside a transaction.

---

## Databases Module — Status: COMPLETE

CRUD → Data Types → ALTER TABLE → Constraints (NOT NULL, UNIQUE, PRIMARY
KEY, CHECK) → Foreign Keys → Joins (INNER/LEFT/RIGHT) → Indexes →
Transactions. Next up: NoSQL/MongoDB.
