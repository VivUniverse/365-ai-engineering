# Arrays — DSA Notes
**AI Engineering for 365 Days | Phase 1**

---

## What is an Array?

In Python, arrays are just **lists**. Unlike C++ or Java, Python lists are dynamic — no fixed size declaration needed. You can add, remove, and access items freely.

The core skill for arrays is **index manipulation** — knowing how to use position numbers to read, write, and move values around efficiently.

---

## Core Concept

| Operation | Description | Time Complexity |
|-----------|-------------|-----------------|
| `items[i]` | Access item at index i | O(1) |
| `items.append(x)` | Add item to end | O(1) |
| `items[-k:]` | Slice last k items | O(k) |
| `items[i:j]` | Slice from i to j | O(k) |
| Loop through all items | Visit every element | O(n) |

---

## Key Patterns

### Tracking Pattern — Find Max / Min

Set your tracker to the first element before the loop. Update inside the loop. Return after the loop.

```python
def find_max(numbers: list) -> int:
    """
    Time Complexity: O(n)

    Tracks the largest value seen so far by iterating through the list once.
    """
    best = numbers[0]

    for num in numbers:
        if num > best:
            best = num

    return best
```

### Backwards Loop — Reverse a List

Use `range(len(items) - 1, -1, -1)` to walk backwards. Three arguments: start, stop (exclusive), step.

```python
def reverse_list(items: list) -> list:
    """
    Time Complexity: O(n)

    Builds a new list by iterating through the original in reverse order.
    """
    result = []

    for i in range(len(items) - 1, -1, -1):
        result.append(items[i])

    return result
```

### Seen Set Pattern — Contains Duplicate

Use a set for O(1) lookups. If the item is already in seen, return True immediately. Otherwise add it and continue.

```python
def contains_duplicate(items: list) -> bool:
    """
    Time Complexity: O(n)

    Uses a set to track seen items. Returns True as soon as a duplicate is found.
    """
    seen = set()

    for item in items:
        if item in seen:
            return True
        seen.add(item)

    return False
```

### Rotation Pattern — Rotate a List

Normalize `k` with modulo first (handles cases where k > list length). Then slice and combine.

```python
def rotate_list(items: list, k: int) -> list:
    """
    Time Complexity: O(n)

    Rotates the list right by k positions using slice and combine.
    Normalizes k with modulo to handle k larger than list length.
    """
    k = k % len(items)
    return items[-k:] + items[:-k]
```

### Chunking Pattern — Chunk a List

Use `range(0, len(items), size)` to jump through the list in steps of `size`. Slice `items[i:i+size]` each iteration.

```python
def chunk_list(items: list, size: int) -> list:
    """
    Time Complexity: O(n)

    Splits a list into chunks of a given size using range with a step argument.
    """
    result = []

    for i in range(0, len(items), size):
        result.append(items[i:i + size])

    return result
```

### Flatten Pattern — Flatten a Nested List

Use `isinstance(item, list)` to check if an element is a list. If it is, loop through it and append each value individually.

```python
def flatten_list(items: list) -> list:
    """
    Time Complexity: O(n)

    Iterates over a list and unpacks any nested lists one level deep.
    """
    result = []

    for item in items:
        if isinstance(item, list):
            for i in item:
                result.append(i)
        else:
            result.append(item)

    return result
```

### Two-Variable Tracking — Second Largest

Track `first` and `second`. When a new largest is found, demote `first` to `second` BEFORE updating `first`.

```python
def find_second_largest(numbers: list) -> int:
    """
    Time Complexity: O(n)

    Tracks the two largest values seen so far using two variables updated in one pass.
    """
    first = None
    second = None

    for num in numbers:
        if first is None or num > first:
            second = first
            first = num
        elif second is None or num > second:
            second = num

    return second
```

### Index Pairing Pattern — Zip Two Lists

Use `range(len(list_a))` to get index numbers. Access both lists at the same index each iteration. Build tuples with `(list_a[i], list_b[i])`.

```python
def zip_lists(list_a: list, list_b: list) -> list:
    """
    Time Complexity: O(n)

    Pairs elements from two lists at the same index into tuples.
    """
    result = []

    for i in range(len(list_a)):
        result.append((list_a[i], list_b[i]))

    return result
```

### Order-Preserving Dedup — Remove Duplicates

Use a set for O(1) duplicate checking and a list to preserve order. Neither alone does both jobs.

```python
def remove_duplicates(items: list) -> list:
    """
    Time Complexity: O(n)

    Removes duplicates while preserving original order using a set for O(1) lookups.
    """
    result = []
    seen = set()

    for item in items:
        if item not in seen:
            result.append(item)
            seen.add(item)

    return result
```

### Set Intersection Pattern — Intersect Two Lists

Convert the second list to a set before the loop for O(1) lookups. Loop through the first list and append any item that exists in the set.

```python
def intersect_lists(list_a: list, list_b: list) -> list:
    """
    Time Complexity: O(n)

    Returns items that appear in both lists by converting list_b to a set for O(1) lookup.
    """
    set_b = set(list_b)
    result = []

    for item in list_a:
        if item in set_b:
            result.append(item)

    return result
```

---

## Key Concepts to Remember

- **Arrays = Python lists.** Dynamic, no size declaration needed.
- **Index manipulation is the core skill** — use `items[i]` to read by position.
- **`range(start, stop, step)`** — three arguments give you full direction control. Negative step walks backwards.
- **Modulo `%`** gives the remainder: `7 % 5 = 2`. Used to normalize rotation values.
- **Rotation pattern**: `items[-k:] + items[:-k]` after normalizing with modulo.
- **Chunking pattern**: `range(0, len(items), size)` jumps by `size` each step.
- **`isinstance(x, list)`** checks whether a value is a list — returns True or False.
- **Sets use `.add()`** not `.append()`.
- **`in` on a set is O(1).** `in` on a list is O(n). Always convert to a set when checking membership repeatedly.
- **Order matters when demoting** — save old `first` into `second` BEFORE overwriting `first`.
- **Two variables working together** — a list for order, a set for speed.

---

## Big O Summary

| Function | Complexity |
|----------|------------|
| find_max | O(n) |
| reverse_list | O(n) |
| contains_duplicate | O(n) |
| rotate_list | O(n) |
| chunk_list | O(n) |
| flatten_list | O(n) |
| find_second_largest | O(n) |
| zip_lists | O(n) |
| remove_duplicates | O(n) |
| intersect_lists | O(n) |
