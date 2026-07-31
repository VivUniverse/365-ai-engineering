# Queues — DSA Notes
**AI Engineering for 365 Days | Phase 1**

---

## What is a Queue?

A Queue is a data structure that follows **FIFO** — First In, First Out.

Think of a restaurant line. The first person to arrive is the first person to be served. You add to the back. You remove from the front.

---

## Core Concept

| Operation | Description | Time Complexity |
|-----------|-------------|-----------------|
| `enqueue(item)` | Add item to the back | O(1) |
| `dequeue()` | Remove and return front item | O(1) |
| `peek()` | Look at front item without removing | O(1) |
| `is_empty()` | Check if queue has no items | O(1) |
| `size()` | Return number of items | O(1) |

> ⚠️ **Critical:** Never use `pop(0)` on a plain Python list as a queue. It looks like O(1) but it's secretly **O(n)** — Python has to shift every remaining item forward. Always use your Queue class.

---

## Queue Implementation

```python
class Queue:
    """
    Time Complexity: O(1) for all operations.

    A FIFO data structure implemented using a Python list.
    Enqueue adds to the back. Dequeue removes from the front using pop(0).
    """

    def __init__(self):
        self.items = []

    def enqueue(self, item):
        """
        Time Complexity: O(1)

        Appends item to the end of the internal list (back of queue).
        """
        self.items.append(item)

    def dequeue(self):
        """
        Time Complexity: O(1)

        Removes and returns the first item (front of queue).
        """
        return self.items.pop(0)

    def peek(self):
        """
        Time Complexity: O(1)

        Returns the first item without removing it.
        """
        return self.items[0]

    def is_empty(self):
        """
        Time Complexity: O(1)

        Returns True if the queue has no items.
        """
        return len(self.items) == 0

    def size(self):
        """
        Time Complexity: O(1)

        Returns the number of items in the queue.
        """
        return len(self.items)
```

---

## Key Patterns

### Sliding Window — Moving Average

Keep a fixed-size queue. Enqueue each new number. When the queue exceeds size `k`, dequeue the oldest item. Track the running total to avoid re-summing every time.

```python
def moving_average(numbers: list, k: int) -> list:
    """
    Time Complexity: O(n)

    Uses a Queue as a sliding window of size k to compute moving averages.
    """
    q = Queue()
    results = []
    total = 0

    for num in numbers:
        q.enqueue(num)
        total += num

        if q.size() > k:
            total -= q.dequeue()

        if q.size() == k:
            results.append(total / k)

    return results
```

### Hot Potato — Circle Elimination

Dequeue from the front and enqueue to the back to simulate passing. After `num` passes, dequeue and discard to eliminate. Repeat until one remains.

```python
def hot_potato(names: list, num: int) -> str:
    """
    Time Complexity: O(n*k)

    Simulates hot potato by rotating items through a queue.
    After num passes, the front item is eliminated.
    """
    q = Queue()
    for name in names:
        q.enqueue(name)

    while q.size() > 1:
        for _ in range(num):
            q.enqueue(q.dequeue())
        q.dequeue()

    return q.dequeue()
```

### Two-Loop Pattern — Printer Queue

Use one loop to load all items into the queue, then a second loop to process them. Never load and process in the same loop.

```python
def print_queue(documents: list) -> None:
    """
    Time Complexity: O(n)

    Simulates a printer processing documents in FIFO order.
    Two separate loops — one to load, one to process.
    """
    q = Queue()
    for doc in documents:
        q.enqueue(doc)

    while not q.is_empty():
        print(f"Printing: {q.dequeue()}")
```

### Task Scheduler — Priority Bump

Every `priority_bump` steps, move the front task to the back instead of processing it. Use a counter that resets on each bump.

```python
def task_scheduler(tasks: list, priority_bump: int) -> None:
    """
    Time Complexity: O(n*k)

    Processes tasks in order. Every priority_bump steps, bumps the front task to the back.
    """
    q = Queue()
    for task in tasks:
        q.enqueue(task)

    counter = 0
    while not q.is_empty():
        counter += 1
        if counter == priority_bump:
            q.enqueue(q.dequeue())
            counter = 0
        else:
            print(f"Processing: {q.dequeue()}")
```

---

## Key Concepts to Remember

- **FIFO** = First In, First Out. The first thing enqueued is the first thing dequeued.
- `pop(0)` on a plain list is **O(n)** — always use a proper Queue class.
- **Two separate loops** — one to load data in, one to process data out. Never mix them.
- `while not q.is_empty()` is the correct way to drain a queue.
- **Sliding window pattern** — fixed-size queue that drops the oldest item when size exceeds `k`.
- **Hot potato pattern** — dequeue front and enqueue to back for passes, dequeue and discard for elimination.
- **O(n*k)** means two nested loops with different variables — multiply them.

---

## Big O Summary

| Function | Complexity |
|----------|------------|
| All Queue methods | O(1) |
| moving_average | O(n) |
| hot_potato | O(n*k) |
| print_queue | O(n) |
| task_scheduler | O(n*k) |
