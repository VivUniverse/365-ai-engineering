# Stacks — DSA Notes
**AI Engineering for 365 Days | Phase 1**

---

## What is a Stack?

A Stack is a data structure that follows **LIFO** — Last In, First Out.

Think of a stack of plates. You add to the top. You remove from the top. The last plate you put on is the first one you take off.

---

## Core Concept

| Operation | Description | Time Complexity |
|-----------|-------------|-----------------|
| `push(item)` | Add item to the top | O(1) |
| `pop()` | Remove and return top item | O(1) |
| `peek()` | Look at top item without removing | O(1) |
| `is_empty()` | Check if stack has no items | O(1) |
| `size()` | Return number of items | O(1) |

All Stack operations are **O(1)** — instant, no matter how big the stack gets.

---

## Stack Implementation

```python
class Stack:
    """
    Time Complexity: O(1) for all operations.

    A LIFO data structure implemented using a Python list.
    All push, pop, peek, is_empty, and size operations run in constant time.
    """

    def __init__(self):
        self.items = []

    def push(self, item):
        """
        Time Complexity: O(1)

        Appends item to the end of the internal list (top of stack).
        """
        self.items.append(item)

    def pop(self):
        """
        Time Complexity: O(1)

        Removes and returns the last item (top of stack).
        """
        return self.items.pop()

    def peek(self):
        """
        Time Complexity: O(1)

        Returns the last item without removing it.
        """
        return self.items[-1]

    def is_empty(self):
        """
        Time Complexity: O(1)

        Returns True if the stack has no items.
        """
        return len(self.items) == 0

    def size(self):
        """
        Time Complexity: O(1)

        Returns the number of items in the stack.
        """
        return len(self.items)
```

---

## Key Patterns

### Reverse a String Using a Stack

Push every character onto the stack, then pop them off. Because of LIFO, they come out in reverse order.

```python
def reverse_string(text: str) -> str:
    """
    Time Complexity: O(n)

    Pushes each character onto a stack, then pops them off in reverse order.
    """
    s = Stack()
    for char in text:
        s.push(char)

    result = ""
    while not s.is_empty():
        result += s.pop()

    return result
```

### Bracket Balancing

Push opening brackets onto the stack. When a closing bracket appears, check if it matches the top of the stack using a dictionary. If the stack is empty at the end, all brackets are balanced.

```python
def is_balanced(text: str) -> bool:
    """
    Time Complexity: O(n)

    Uses a stack to verify every opening bracket has a matching closing bracket.
    """
    s = Stack()
    matches = {")": "(", "]": "[", "}": "{"}

    for char in text:
        if char in "([{":
            s.push(char)
        elif char in ")]}":
            if s.is_empty() or s.pop() != matches[char]:
                return False

    return s.is_empty()
```

### Reverse Words in a Sentence

Split the sentence into words, push each word onto the stack, then pop them all off to reverse the order.

```python
def reverse_words(sentence: str) -> str:
    """
    Time Complexity: O(n)

    Pushes each word onto a stack, then pops them off to reverse word order.
    """
    s = Stack()
    for word in sentence.split():
        s.push(word)

    result = []
    while not s.is_empty():
        result.append(s.pop())

    return " ".join(result)
```

---

## Key Concepts to Remember

- **LIFO** = Last In, First Out. The last thing pushed is the first thing popped.
- Use `while not s.is_empty()` when draining a stack — safer than looping over the list directly.
- Docstrings live **inside** the function, not above it.
- The `matches` dictionary maps closers to openers: `{")": "("}` — closer is the key, opener is the value.
- `if __name__ == "__main__":` guard prevents test code from running when the file is imported.

---

## Big O Summary

| Function | Complexity |
|----------|------------|
| All Stack methods | O(1) |
| reverse_string | O(n) |
| is_balanced | O(n) |
| reverse_words | O(n) |
