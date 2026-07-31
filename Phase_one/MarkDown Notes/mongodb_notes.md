# MongoDB Notes
**AI Engineering for 365 Days — Phase 1**
**Module: NoSQL / MongoDB**

---

## Topic 1 — Document Model

MongoDB stores data as **documents** — collections of key-value pairs.

```js
{
  name: "Marcus",
  age: 20,
  gpa: 3.70,
  is_enrolled: true
}
```

### SQL vs MongoDB Terminology

| PostgreSQL | MongoDB |
|---|---|
| Database | Database |
| Table | Collection |
| Row | Document |

### Schema-less
In PostgreSQL, every row must follow the exact same column structure. In MongoDB, documents in the same collection **do not** have to match each other. This is called being **schema-less** — no enforced structure.

```js
// All three can live in the same collection — no errors
{ name: "Marcus", age: 20, gpa: 3.70 }
{ name: "Priya", age: 18, scholarship: true }
{ name: "Devon" }
```

---

## Topic 2 — CRUD in MongoDB

### Create

**Insert one document:**
```js
db.students.insertOne({
  name: "Marcus",
  age: 20,
  gpa: 3.70,
  is_enrolled: true
})
```

**Insert multiple documents:**
```js
db.students.insertMany([
  { name: "Priya", age: 18, gpa: 3.85, is_enrolled: true },
  { name: "Devon", age: 25, gpa: 2.90, is_enrolled: false }
])
```

> **Note:** MongoDB automatically assigns a unique `_id` to every document on insert. No need to define a primary key manually.

> **Note:** Unlike PostgreSQL's `PRIMARY KEY`, MongoDB will **not** block you from inserting a duplicate document. Each copy gets its own unique `_id`.

### Read

**Get all documents:**
```js
db.students.find()
```
Equivalent of `SELECT * FROM students` in PostgreSQL.

### Update

**Update one document:**
```js
db.students.updateOne(
  { name: "Devon" },
  { $set: { is_enrolled: false } }
)
```
Two arguments: the **filter** (which document to find) and the **update** (what to change using `$set`).

### Delete

**Delete one document:**
```js
db.students.deleteOne({ name: "Marcus" })
```
Deletes the **first** matching document it finds.

---

## Topic 3 — Querying & Filtering

Pass a filter document inside `find()` to get specific results.

**Plain match (exact value):**
```js
db.students.find({ is_enrolled: true })
```
Equivalent of `SELECT * FROM students WHERE is_enrolled = true`.

### Comparison Operators

| Operator | Meaning | Example |
|---|---|---|
| `$gt` | greater than | `{ age: { $gt: 18 } }` |
| `$lt` | less than | `{ age: { $lt: 25 } }` |
| `$gte` | greater than or equal to | `{ age: { $gte: 20 } }` |
| `$lte` | less than or equal to | `{ age: { $lte: 20 } }` |
| `$ne` | not equal to | `{ is_enrolled: { $ne: true } }` |
| `$in` | matches any value in a list | `{ name: { $in: ["Marcus", "Priya"] } }` |

**Example:**
```js
db.students.find({ gpa: { $gt: 3.75 } })
// Returns only Priya (3.85) — Marcus (3.70) and Devon (2.90) excluded
```

---

## Topic 4 — Embedding vs. Referencing

When data is related (like students and their courses), MongoDB gives you two options.

### Option 1 — Embedding
Put the related data **directly inside** the document.

```js
{
  name: "Marcus",
  age: 20,
  courses: ["PYTHON 101", "SQL 101"]
}
```

Everything lives in one place. Fast reads, no linking required.

### Option 2 — Referencing
Keep related data in a **separate collection** and link by a shared value.

```js
// students collection
{ name: "Marcus", age: 20 }

// courses collection
{ course_name: "PYTHON 101", student_name: "Marcus" }
```

Similar to PostgreSQL's foreign key approach — two separate collections linked by a value.

### Critical Difference from PostgreSQL
PostgreSQL's `FOREIGN KEY` **blocks** invalid inserts (e.g. a course for a student that doesn't exist). MongoDB does **not** enforce this. A broken reference creates no error — nothing stops you from inserting a course for a student that doesn't exist in the students collection.

### When to Use Each

| Use Embedding when... | Use Referencing when... |
|---|---|
| Data belongs together | Data is large or changes frequently |
| You always need both at the same time | Data is shared across many documents |
| You want fast, simple reads | Embedding would create too much duplication |

> **Rule of thumb:** When in doubt, **embed**. Avoids the broken link risk entirely.

**Hands-on example — embedding courses into Marcus:**
```js
db.students.updateOne(
  { name: "Marcus" },
  { $set: { courses: ["PYTHON 101", "SQL 101"] } }
)
```

---

## Topic 5 — Indexes in MongoDB

An index is a separate lookup structure MongoDB builds behind the scenes — like the index at the back of a textbook. Instead of scanning every document to find one, MongoDB jumps straight to it.

Without an index: MongoDB reads every document top to bottom (slow at scale).
With an index: MongoDB jumps directly to the match (fast).

### Creating an Index

```js
db.students.createIndex({ name: 1 })
```

- `1` = ascending order (A → Z)
- `-1` = descending order (Z → A)

> **New vs. PostgreSQL:** PostgreSQL didn't require a direction argument. MongoDB does.

### Viewing Indexes

```js
db.students.getIndexes()
```

**Output:**
```js
[
  { v: 2, key: { _id: 1 }, name: '_id_' },
  { v: 2, key: { name: 1 }, name: 'name_1' }
]
```

### The Automatic `_id` Index
MongoDB **automatically** creates an index on `_id` the moment a collection is created. You never have to ask for it. This is different from PostgreSQL, where indexes had to be created manually.

> **Note:** Indexes are visible via `getIndexes()` but are not queryable as if they were a data field — same distinction as in PostgreSQL where an index is not a column.

---

## Topic 6 — Aggregation Pipeline

The aggregation pipeline lets you process and calculate across documents — the MongoDB equivalent of `GROUP BY` + `AVG()` in PostgreSQL.

Think of it as an **assembly line**: data goes in one end, passes through a series of stages, and a result comes out the other end.

### Key Stages

| Stage | What it does | SQL equivalent |
|---|---|---|
| `$match` | Filters documents | `WHERE` |
| `$group` | Groups and calculates | `GROUP BY` + aggregate function |

### Example — Average GPA of enrolled students

```js
db.students.aggregate([
  { $match: { is_enrolled: true } },
  { $group: { _id: null, avgGpa: { $avg: "$gpa" } } }
])
```

**Breaking it down:**
- `$match: { is_enrolled: true }` → filters to enrolled students only (Marcus, Priya — Devon excluded here)
- `$group` → groups the remaining documents
  - `_id: null` → don't group by any specific field, calculate across everyone
  - `avgGpa` → the name we're giving the result (can be anything)
  - `$avg: "$gpa"` → calculate the average of the `gpa` field

**Output:**
```js
[ { _id: null, avgGpa: 3.775 } ]
```

Marcus (3.70) + Priya (3.85) = 7.55 ÷ 2 = **3.775**
Devon is excluded because `$match` removes him **before** `$group` ever runs.

### The `$` Symbol — Two Different Jobs
Watch out for this same-word-different-meaning trap:

| Context | What `$` means | Example |
|---|---|---|
| Query operators (Topic 3) | Operator prefix | `$gt`, `$match`, `$group` |
| Inside `$group` | Field value reference | `"$gpa"` means "the value of the gpa field" |

---

## Current Collection State

**Database:** `ai_engineering`
**Collection:** `students`

```js
[
  { _id: ObjectId('...'), name: 'Marcus', age: 20, gpa: 3.7, is_enrolled: true, courses: ['PYTHON 101', 'SQL 101'] },
  { _id: ObjectId('...'), name: 'Priya',  age: 18, gpa: 3.85, is_enrolled: true },
  { _id: ObjectId('...'), name: 'Devon',  age: 25, gpa: 2.9,  is_enrolled: false }
]
```

**Indexes on students collection:**
- `_id_` (automatic)
- `name_1` (created manually this session, ascending)

---

## Quick Reference — mongosh Commands

| Action | Command |
|---|---|
| Switch/create database | `use <dbname>` |
| Insert one document | `db.<collection>.insertOne({...})` |
| Insert many documents | `db.<collection>.insertMany([{...}, {...}])` |
| Read all documents | `db.<collection>.find()` |
| Read with filter | `db.<collection>.find({ key: value })` |
| Update one document | `db.<collection>.updateOne({ filter }, { $set: { key: value } })` |
| Delete one document | `db.<collection>.deleteOne({ filter })` |
| Create index | `db.<collection>.createIndex({ field: 1 })` |
| View indexes | `db.<collection>.getIndexes()` |
| Aggregation pipeline | `db.<collection>.aggregate([{ $match: {...} }, { $group: {...} }])` |
