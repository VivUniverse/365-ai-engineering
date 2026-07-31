# SQLAlchemy — Full Module Recap

**AI Engineering for 365 Days** | Day 62 (start) → Day 71 (complete) | Six chunks, zero prior exposure to any of it going in

---

## Status: ✅ COMPLETE — all six chunks

`sqlalchemy` 2.0.51 (with `greenlet` 3.5.3, `typing_extensions` 4.16.0), `psycopg2-binary` 2.9.12, `alembic` 1.18.5 (with `Mako` 1.3.12, `MarkupSafe` 3.0.3).

---

## Chunk 1 — Declarative Models
**Complete Day 63**

- **ORM concept** (class ↔ table, instance ↔ row) — taught via form-template/filing-cabinet analogy, needed a second pass to land
- **`Base` / `DeclarativeBase`** — light refresher, strong prior OOP background made this quick
- **`__tablename__`** — needed a second analogy pass
- **`Mapped[...]` / `mapped_column()`** — drilled with 4 reps (name/age/is_enrolled/gpa), all correct
- **`primary_key=True`** — two casing slips (`primaryKey`) before landing on snake_case
- **`nullable=False`** — correct first try
- **`CheckConstraint`** — first answer described it as filtering existing rows (like `WHERE`); corrected via "guard at the door" framing — it fires on INSERT/UPDATE, blocking bad data before storage. Learned it's a separate class-level object inside `__table_args__`, not a column-level keyword argument. First code attempt had two syntax bugs (`CheckConstraints` typo, missing trailing tuple comma) — self-identified "a comma!!!" as the fix
- **`enrollment_date` / `Mapped[date]`** — needed to learn `date()` takes three integer args, not a string. Also learned that a lowercase `date` breaking PascalCase convention was what caused confusion between the class and the function
- **`email` / `unique=True`** — correctly self-reasoned that a second `NULL` isn't blocked by a unique constraint, since SQL never treats two `NULL`s as equal

### Final Chunk 1 `Student` class
```python
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy import CheckConstraint
from datetime import date

class Base(DeclarativeBase):
    pass

class Student(Base):
    __tablename__ = "students"
    name: Mapped[str] = mapped_column(primary_key=True, nullable=False)
    age: Mapped[float] = mapped_column()
    is_enrolled: Mapped[bool] = mapped_column()
    gpa: Mapped[float] = mapped_column()
    enrollment_date: Mapped[date] = mapped_column()
    email: Mapped[str] = mapped_column(unique=True)

    __table_args__ = (
        CheckConstraint("age > 0"),
    )
```

---

## Chunk 2 — Engine & Connecting
**Complete Day 64**

- **Connection strings** — built the full `postgresql://user:pass@host:port/dbname` string correctly on the second attempt
- **`create_engine()`** — correctly predicted it does nothing observable on its own (lazy)
- **`Base.metadata.create_all(engine)`** — first attempt had a method-name typo (`create_engine` instead of `create_all`) and an incomplete import. Learned the key concept here: a class's body executes and has side effects (like registering onto `Base.metadata`) just by being *defined*, with zero instances created — proven via a live `class Dog: print(...)` experiment
- **Real four-step debugging chain**, each self-diagnosed with guidance:
  1. `ModuleNotFoundError: No module named 'psycopg2'` → installed `psycopg2-binary`
  2. `password authentication failed` → connection string still held a placeholder password
  3. Self-introduced slot error while editing → `fe_sendauth: no password supplied`
  4. `FATAL: database "mydatabase" does not exist` → ran `CREATE DATABASE mydatabase;` in `psql`

### Final Chunk 2 script
```python
from sqlalchemy import create_engine
from models import Base, Student

engine = create_engine("postgresql://postgres:[real_password]@localhost:5432/mydatabase")
Base.metadata.create_all(engine)
```

---

## Chunk 3 — Sessions
**Complete Day 65**

- **Same-word-different-meaning trap, confirmed**: first guessed `session.commit()` was like `git commit` (not SQL `COMMIT`) — corrected once isolated to "what does each commit actually make permanent?"
- **`Session(engine)`** — landed via a shopping-cart analogy (Google Docs analogy tried first, didn't land). Correctly predicted it does nothing observable alone (same lazy principle as `create_engine()`)
- **`.add()`** — "put the book in the cart." Correctly predicted an un-`.add()`'d `Student` would never appear even after `.commit()`
- **`.commit()`** — "Place Order" step of the cart. One precision correction needed: it *writes staged changes permanently*, it doesn't "connect the instance to the database" (that's the Engine's job)
- **Real debugging detour, self-resolved**: predicted 4 rows in `mydatabase`, got 1. Root cause: two separate databases (`ai_engineering` from the SQL module vs. `mydatabase`, fresh for SQLAlchemy) sharing an identical table shape. Confirmed by checking `\dt`/`\c` directly. Decision made: keep them deliberately separate going forward
- **`.rollback()`** — extended the cart analogy (discarding the whole staged cart). Correctly predicted a staged-but-uncommitted `Student` ("Jordan") would not survive a rollback. One follow-up prediction was initially wrong (conflated a new rollback with reverting an already-committed row from a prior run) — corrected via one isolated question

### Final Chunk 3 scripts
```python
# Create — Alex
from sqlalchemy.orm import Session
from models import Base, Student
from sqlalchemy import create_engine

engine = create_engine("postgresql://postgres:[real_password]@localhost:5432/mydatabase")
session = Session(engine)

new_student = Student(
    name="Alex", age=21.0, is_enrolled=True, gpa=3.5,
    enrollment_date="2024-09-01", email="Alex@test.com"
)
session.add(new_student)
session.commit()
```
```python
# Rollback — Jordan, discarded (same imports/engine)
new_student = Student(
    name="Jordan", age=22.0, is_enrolled=True, gpa=3.2,
    enrollment_date="2024-02-10", email="Jordan@test.com"
)
session.add(new_student)
session.rollback()
```

---

## Chunk 4 — CRUD Through the ORM
**Complete Day 66**

- **`session.get(Student, "Alex")`** — anchored to `SELECT * FROM students WHERE name = 'Alex';`. Correctly self-reasoned it returns a full `Student` instance, not a dict
- **Real verification detour**: first `.get()` prediction included values (`23.0, 3.8`) that were actually just uncommitted leftovers sitting in an old, never-run script — not real database state. Traced through three correct sub-answers, then verified directly against live `psql`
- **`select()`** — anchored to `SELECT * FROM students WHERE gpa > 3.0;`. Correctly predicted, unprompted, that only Alex would match a `gpa > 3.0` filter. A second student, Hanna, was added specifically to build a real two-row filter test
- **ORM Update** (fetch-mutate-commit: `alex = session.get(...)`, `alex.gpa = 3.9`, `session.commit()`) — correctly refused to guess at the underlying dirty-tracking mechanism before being taught it ("I will not guess. I do not know.") rather than offering a plausible wrong theory. First full-row prediction repeated the earlier ghost `age=23.0` value — self-caught once pointed back to real `psql` output
- **`session.delete()`** — fetch-then-delete-then-commit, contrasted directly against Update's fetch-mutate-commit shape
- **Real debugging sequence, worked through mostly independently**: predicted `ObjectDeletedError` after deleting Hanna; got a clean print instead, because of leftover dead code from an earlier draft still sitting in the script. After removing it, a second run produced a genuinely different real error (`UnmappedInstanceError`), correctly traced to Hanna already being deleted by the first run. Final synthesis: an already-loaded, cached attribute doesn't trigger a fresh database check by default — that's why the first (contaminated) run didn't error

### Chunk 4 final state
`mydatabase`'s `students` table ended this chunk with exactly 1 row — Alex, gpa updated to 3.9. Hanna was added mid-session for testing, then deleted as part of the Delete teaching sequence.

---

## Chunk 5 — Relationships
**Started Day 67, complete Day 71**

- **Relationship taxonomy** (one-to-one, one-to-many, many-to-many) — correctly self-derived students-and-courses as many-to-many from lived experience, before the taxonomy was even taught
- **Foreign Key** — corrected from an initial vague definition to the real concept: a pointer to a real row (via a Primary Key), not a copy of its text
- **Primary Key** — took several passes to land cleanly on "identifies unique records"
- **Real gap discovered**: `students.name` was the table's only real primary key — no separate `id` column existed. Flagged as a genuine issue needing a migration, not just a teaching example, since `Base.metadata.create_all()` never alters existing tables
- **`Course` class built** — caught and fixed an unintended composite key, and a misconception that `primary_key=True` auto-generates values (it only enforces uniqueness on whatever value is supplied)
- **`Enrollment` class built** — own `id`, `student_id`/`course_id` as `ForeignKey`s. Self-reasoned why `Enrollment` needs its own separate `id` rather than reusing the FK columns
- **`relationship()` / `back_populates`** — the final new syntax. Self-reasoned the core distinction unprompted: a `ForeignKey` gives only a raw id needing a manual lookup; `relationship()` auto-returns the full related object. Also self-reasoned why `Student.enrollments` needs `Mapped[list["Enrollment"]]` (one student, many enrollments) while `Enrollment.student` needs plain `Mapped["Student"]` (one enrollment, one student)
- Two self-corrected bugs while writing it: a touch-typing slip (`elrollments`), and a `back_populates("enrollments")` function-call typo instead of the correct `back_populates="enrollments"` keyword syntax. One import bug also self-diagnosed: `relationship` belongs in `sqlalchemy.orm`, not plain `sqlalchemy`

---

## Chunk 6 — Migrations (Alembic)
**Started Day 68, complete Day 71**

- **Core concept**: Alembic tracks table-*structure* changes as ordered, saved steps — distinct from SQLAlchemy CRUD, which handles row *values*
- **`alembic init`** — a real PATH issue hit immediately (`'alembic' is not recognized`), fixed via `py -m alembic ...` instead of bare `alembic`
- **`alembic.ini` config** — `script_location` and `sqlalchemy.url` both configured
- **Major bug hunt (Day 69)**, self-diagnosed with guidance across two layers:
  1. `env.py` needed `Base` imported and `target_metadata = Base.metadata` set — a relative import failed silently, fixed via `sys.path.append(...)` plus a plain import instead
  2. A leftover typo folder `alembi` (missing the final "c," from an earlier mistyped `alembic init`) was silently absorbing every `env.py` edit — found via a debug `print()` that never fired, meaning the real `env.py` wasn't executing at all
- **`f7fcb1e47e01`** applied Day 69 — added `students.id` (auto-increment column) and created `courses`. Real gap discovered afterward: this only added the *column*, never an actual **primary key constraint** — and `students.name`'s original PK (`students_pkey`) was never dropped either
- **Two hand-written migrations** built to fix the gap:
  - `14ef05db97d5` — ADD `pk_students` to `id`
  - `41c8e5a1c12c` — DROP `students_pkey` from `name` (real constraint name confirmed via `psql`)
- **The chain bug**: these two were initially chained in the WRONG order (ADD before DROP), which Postgres rejected outright — `multiple primary keys for table "students" are not allowed`, since a table can never hold two primary keys at once, even momentarily
- **Day 70 session paused mid-fix** due to fatigue — a good, deliberate call, consistent with the same judgment shown on Day 69
- **Day 71**: re-grounded fully with a fresh-mind recap, then correctly re-chained all `down_revision` values:
  - `41c8e5a1c12c` → `f7fcb1e47e01`
  - `14ef05db97d5` → `41c8e5a1c12c`
  - `19ba1c1eb97a` → `14ef05db97d5`
- `py -m alembic upgrade head` ran clean. Full `psql` verification confirmed: Alex intact at `id = 1`, `courses`/`enrollments` tables created correctly, `alembic_version` at head, and `pg_constraint` confirmed `pk_students` (type `p`) present with `students_pkey` fully gone

---

## Final Schema (`mydatabase`, verified live)

```python
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy import CheckConstraint, ForeignKey
from datetime import date

class Base(DeclarativeBase):
    pass

class Student(Base):
    __tablename__ = "students"
    name: Mapped[str] = mapped_column(nullable=False)
    id: Mapped[int] = mapped_column(primary_key=True)
    age: Mapped[float] = mapped_column()
    is_enrolled: Mapped[bool] = mapped_column()
    gpa: Mapped[float] = mapped_column()
    enrollment_date: Mapped[date] = mapped_column()
    email: Mapped[str] = mapped_column(unique=True)

    enrollments: Mapped[list["Enrollment"]] = relationship(back_populates="student")

    __table_args__ = (
        CheckConstraint("age > 0"),
    )

class Course(Base):
    __tablename__ = "courses"
    course_name: Mapped[str] = mapped_column(nullable=False)
    id: Mapped[int] = mapped_column(primary_key=True)

class Enrollment(Base):
    __tablename__ = "enrollments"
    id: Mapped[int] = mapped_column(primary_key=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("students.id"))
    course_id: Mapped[int] = mapped_column(ForeignKey("courses.id"))
    student: Mapped["Student"] = relationship(back_populates="enrollments")
```

**Live database state**: `students.id` is the real primary key (`pk_students`), Alex intact at `id = 1`; `courses` exists (0 rows); `enrollments` exists with correct FK columns to both tables (0 rows); `alembic_version` at head (`19ba1c1eb97a`).

---

*Ten days, six chunks, zero prior exposure to any of it. Every bug traced to a real root cause, every fix verified against a real running database — not one step skipped.*
