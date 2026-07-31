# Hash Maps — DSA Notes
**AI Engineering for 365 Days | VivUniverse**

---

## What Is a Hash Map?

A Hash Map is just a **Python dictionary**. Same thing, different context. When engineers say "hash map" they mean a data structure that stores key-value pairs and lets you look things up in **O(1)** time.

```python
freq = {}       # This is a hash map
freq["apple"] = 3   # key → value
```

---

## Core Concept — Why Hash Maps?

Instead of searching through a list one by one (O(n)), a hash map lets you **store and retrieve information instantly (O(1))** using a key.

```python
# Slow way — O(n)
for item in items:
    if item == target:
        return True

# Fast way — O(1) lookup
if target in freq:   # checks keys only
    return True
```

---

## The Three Dictionary Access Methods

```python
freq = {"apple": 3, "banana": 2}

freq.keys()    # dict_keys(['apple', 'banana'])   — items only
freq.values()  # dict_values([3, 2])              — counts only
freq.items()   # dict_items([('apple', 3), ('banana', 2)]) — both together
```

**Rule:** Use `.items()` when you need both the key AND the value at the same time.

```python
for key, value in freq.items():
    print(key, value)
```

---

## Pattern 1 — Frequency Map (The Foundation)

Count how many times each item appears.

```python
def count_frequencies(items):
    """
    Time Complexity: O(n)

    Counts how many times each item appears in the list and returns a dict.
    """
    freq = {}

    for item in items:
        if item in freq:
            freq[item] += 1
        else:
            freq[item] = 1

    return freq
```

**Key rule:** `item` is the loop variable — never hardcode specific strings as keys.

---

## Pattern 2 — Two-Pass Hash Map

Build the map first. Use the map second. Never combine into one pass when the answer depends on the full picture.

```python
def first_non_repeating(s):
    """
    Time Complexity: O(n)

    Returns the first character in the string that appears exactly once.
    """
    freq = {}

    # Pass 1 — build the map
    for char in s:
        if char in freq:
            freq[char] += 1
        else:
            freq[char] = 1

    # Pass 2 — use the map
    for char in s:
        if freq[char] == 1:
            return char

    return None  # outside the loop — not inside
```

**Critical rule:** `return None` goes **outside** the loop. Inside the loop it kills the function too early.

---

## Pattern 3 — Complement Lookup (Two Sum)

Store what you've seen so far. Look up what you need in O(1) instead of searching.

```python
def two_sum(numbers, target):
    """
    Time Complexity: O(n)

    Returns the indices of two numbers that add up to the target.
    """
    seen = {}

    for index, num in enumerate(numbers):
        complement = target - num   # the number you NEED, not the number you HAVE

        if complement in seen:
            return [seen[complement], index]

        seen[num] = index

    return None
```

**Critical rules:**
- Formula is `target - num`, NOT `num - target`
- `enumerate()` is a built-in — `enumerate(numbers)`, not `numbers.enumerate()`
- Index comes first when unpacking: `for index, num in enumerate(...)`

---

## Pattern 4 — Grouping

Key is the **shared property**. Value is a **list** of items that share it.

```python
def group_by_length(words):
    """
    Time Complexity: O(n)

    Groups words by their length and returns a dict mapping length to list of words.
    """
    groups = {}

    for word in words:
        key = len(word)

        if key not in groups:
            groups[key] = [word]    # create new list
        else:
            groups[key].append(word)  # add to existing list

    return groups
```

**Key rule:** Use `if/else` — if key doesn't exist, create it with `[word]`. If it does, `.append()`.

---

## Pattern 5 — Filtering with Frequency Map

Build the map first, then filter using `.items()`.

```python
def find_duplicates(items):
    """
    Time Complexity: O(n)

    Returns a list of all items that appear more than once.
    """
    freq = {}

    for item in items:
        if item in freq:
            freq[item] += 1
        else:
            freq[item] = 1

    result = []

    for key, value in freq.items():
        if value > 1:
            result.append(key)   # append the KEY, not the value

    return result
```

**Critical rule:** Append `key` (the item), not `value` (the count).

---

## Pattern 6 — Tracking Best Item

Use two variables together. Update both at the same time.

```python
def most_frequent(items):
    """
    Time Complexity: O(n)

    Returns the item that appears the most times in the list.
    """
    freq = {}

    for item in items:
        if item in freq:
            freq[item] += 1
        else:
            freq[item] = 1

    best_item = None
    best_count = 0

    for key, value in freq.items():
        if value > best_count:
            best_item = key     # assignment direction: variable = value
            best_count = value

    return best_item
```

**Critical rules:**
- `best_item = key` not `key = best_item`
- `best_count = value` not `value = best_count`
- Update **both** variables together when a new best is found

---

## Pattern 7 — Comparing Two Frequency Maps

Build two separate maps. Compare them directly with `==`.

```python
def is_anagram(s, t):
    """
    Time Complexity: O(n)

    Returns True if s and t are anagrams of each other, False otherwise.
    """
    freq_s = {}
    freq_t = {}

    for char in s:
        if char in freq_s:
            freq_s[char] += 1
        else:
            freq_s[char] = 1

    for char in t:
        if char in freq_t:
            freq_t[char] += 1
        else:
            freq_t[char] = 1

    return freq_s == freq_t   # Python compares keys and values automatically
```

---

## Pattern 8 — String Preprocessing + Frequency Map

Use `.lower()` and `.split()` to clean input before building the map.

```python
def word_count(sentence):
    """
    Time Complexity: O(n)

    Counts how many times each word appears in the sentence.
    """
    freq = {}
    words = sentence.lower().split()   # .split() with no argument handles multiple spaces

    for word in words:
        if word in freq:
            freq[word] += 1
        else:
            freq[word] = 1

    return freq
```

**Note:** `.split()` with no argument is better than `.split(" ")` — handles multiple spaces automatically.

---

## Big O Summary

| Operation | Complexity | Why |
|---|---|---|
| Build frequency map | O(n) | One loop through n items |
| Lookup in dict (`in`) | O(1) | Hash map, instant access |
| Two-pass hash map | O(n) | Two separate O(n) loops = O(n) |
| Grouping | O(n) | One loop |
| Filtering with `.items()` | O(n) | One loop |
| Tracking best item | O(n) | One loop |
| Comparing two dicts | O(n) | Python checks all keys and values |

---

## Recurring Errors to Watch

- Using `num - target` instead of `target - num` for complement
- Calling `list.enumerate()` instead of `enumerate(list)`
- Putting `return None` **inside** the loop instead of outside
- Looping through `.values()` and appending the count instead of the key
- Reversing assignment direction: `key = best_item` instead of `best_item = key`
- Passing lists into a function expecting strings

---

*Hash Maps complete ✅ — Q13 through Q20*
