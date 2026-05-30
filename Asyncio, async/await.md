📓 YOUR NOTES — asyncio & async/await (Foundations)

asyncio & async/await — Core Concepts
Why it exists
Python is synchronous by default — one thing at a time. For I/O-bound tasks (API calls, file reads, database queries), this wastes time by sitting idle while waiting. asyncio lets other code run during that wait time.

Rule of thumb: asyncio is for I/O-bound work (waiting on the outside world), NOT CPU-bound work (heavy computation).


The 5 Core Building Blocks
async def — Defines a coroutine. A function that knows how to pause.
pythonasync def my_coroutine():
    pass

Calling my_coroutine() does NOT run it — it returns a coroutine object. You must await it or pass it to asyncio.run().


asyncio.run() — Starts the event loop and runs your top-level coroutine. Call once at the entry point.
pythonasyncio.run(main())

await — Pauses the current coroutine and yields control back to the event loop until the awaited thing is done. Can only be used inside async def.
pythonasync def example():
    await asyncio.sleep(1)  # pause HERE, let other coroutines run

asyncio.sleep(n) — Async pause for n seconds. Unlike time.sleep(), it does NOT block other coroutines.
FunctionBlocks everything?time.sleep(1)✅ Yes — freezes the whole programasyncio.sleep(1)❌ No — only pauses this coroutine

asyncio.gather(*coroutines) — Runs multiple coroutines concurrently and waits for all to complete.
pythonawait asyncio.gather(
    task("A", 1),
    task("B", 2),
    task("C", 3),
)
# Total time: 3s (not 6s) — they run at the same time

The Event Loop
The invisible engine that powers asyncio. It manages all coroutines, runs one until it hits an await, switches to another, and returns when the awaited work is ready. asyncio.run() creates and manages it automatically.

Full Working Example
pythonimport asyncio

async def task(name, delay):
    print(f"{name} starting...")
    await asyncio.sleep(delay)
    print(f"{name} done after {delay}s!")

async def main():
    await asyncio.gather(
        task("Download", 3),
        task("Database query", 1),
        task("API call", 2),
    )

asyncio.run(main())

# Output order: all start immediately, finish by shortest delay first
# Total time: 3s (not 6s)

Key Rules to Remember

await can only be used inside async def
Never use time.sleep() in async code — always use asyncio.sleep()
asyncio.run() is called once at the top level only
asyncio is concurrent, not parallel — one thread, smart switching


### Retry System — Q9

Use a while True loop with try/except to retry until success.
Break out of the loop in the else block when the task succeeds.

async def fetch_data(attempt):
    await asyncio.sleep(1)
    if attempt < 3:
        print(f"Attempt {attempt} failed...")
        raise Exception("Something went wrong")
    else:
        print("Data fetched successfully!")

async def fetch_with_retry():
    attempt = 1
    while True:
        try:
            await fetch_data(attempt)
        except Exception:
            attempt += 1
        else:
            break

---

### asyncio.wait_for() — Q10

Cancels a coroutine automatically if it exceeds the timeout.
Raises asyncio.TimeoutError when cancelled.
Always use asyncio.TimeoutError explicitly — portable across Python versions.

try:
    await asyncio.wait_for(long_task(), timeout=3)
except asyncio.TimeoutError:
    print("Task timed out!")

---

### asyncio.create_task() — Q11

Schedules a coroutine to run immediately in the background.
Returns a Task object you can await later.
NEVER await create_task() on creation — assign it first.
Create ALL tasks before awaiting ANY of them for true concurrency.

task1 = asyncio.create_task(brew_coffee())
task2 = asyncio.create_task(toast_bread())
await task1
await task2

---

### Return Values from Tasks — Q12

Tasks can return values. Capture them with result = await task.
Functions should return data. Only print at the top level (main).
This allows storing, passing, and reusing data — printing throws it away.

async def fetch_temperature(city):
    await asyncio.sleep(2)
    return f"{city}: 72°F"

async def main():
    task1 = asyncio.create_task(fetch_temperature("Austin"))
    result1 = await task1
    print(result1)

---

### Chaining Tasks — Q13

Pass the result of one task as the argument to the next.
Await task1 fully before creating task2 — this is intentionally sequential.

async def main():
    task1 = asyncio.create_task(get_user_id("VivUniverse"))
    result1 = await task1
    task2 = asyncio.create_task(get_user_data(result1))
    result2 = await task2
    print(result2)

---

### Task Cancellation — Q14

task.cancel() sends a cancellation signal to a running task.
Await the task inside try/except to catch asyncio.CancelledError.
Give the task time to start with await asyncio.sleep(n) before cancelling.

task = asyncio.create_task(long_operation())
await asyncio.sleep(2)
task.cancel()
try:
    await task
except asyncio.CancelledError:
    print("Operation cancelled!")

---

### Cancellation with Cleanup — Q15

Store shared data (like filename) as a variable in main() before
creating the task. This makes it accessible everywhere including
inside the except block.

async def main():
    filename = "report.pdf"
    task1 = asyncio.create_task(download_file(filename))
    await asyncio.sleep(3)
    task1.cancel()
    try:
        await task1
    except asyncio.CancelledError:
        print(f"Download cancelled! Cleaning up {filename}...")


# asyncio Queues — Notes
**365-Day AI Engineering | Phase 1 | Stream Notes**

---

## 1. asyncio.Queue — The Basics

A Queue is a line of work. Items go in one end, get processed out the other. This is the backbone of AI pipelines — jobs pile up, workers chew through them.

```python
import asyncio

queue = asyncio.Queue()

await queue.put("item")    # Add an item to the queue
item = await queue.get()   # Pull the next item out
queue.task_done()          # Signal that item is finished
await queue.join()         # Block until ALL items are task_done()
```

### The await Rule for Queues

| Method | await? | Why |
|---|---|---|
| `queue.put()` | ✅ Yes | Waits if queue is full |
| `queue.get()` | ✅ Yes | Waits if queue is empty |
| `queue.join()` | ✅ Yes | Waits until all jobs done |
| `queue.task_done()` | ❌ No | Fires instantly — just flips a flag |

---

## 2. Producer / Consumer Pattern

The core queue pattern. One side loads work, the other side processes it.

```python
import asyncio

queue = asyncio.Queue()

async def producer(queue):
    for i in range(1, 6):
        await queue.put(f"job_{i}")
        print(f"📥 Queued: job_{i}")

async def consumer(name, queue):
    while True:
        item = await queue.get()           # Pull next job
        print(f"⚙️ [{name}] processing {item}...")
        await asyncio.sleep(1)             # Simulate work
        print(f"✅ [{name}] done with {item}")
        queue.task_done()                  # ALWAYS call this after get()

async def main():
    await producer(queue)                  # Fill the queue first

    task1 = asyncio.create_task(consumer("Worker A", queue))
    task2 = asyncio.create_task(consumer("Worker B", queue))

    await queue.join()                     # Wait until all items are task_done()

    task1.cancel()                         # Workers are in while True — cancel them
    task2.cancel()

    print("🏁 All jobs complete.")

asyncio.run(main())
```

### Key Rules
- **Every `get()` needs exactly one `task_done()`** — think of it like picking up a package and signing the receipt. Doesn't matter what's in it. You always sign.
- **`queue.join()` waits forever if `task_done()` is never called** — don't skip it.
- **Workers use `while True`** — they keep pulling until cancelled or broken out of.

---

## 3. Sentinel Values — Clean Worker Shutdown

Instead of cancelling workers from outside, send them a **secret stop signal** — a sentinel value. The worker sees it and exits itself cleanly.

```python
# None is the standard sentinel
await queue.put(None)

# Worker checks for it
async def worker(queue):
    while True:
        item = await queue.get()
        if item is None:          # Sentinel detected — shut down
            queue.task_done()
            break                 # Exit the while True cleanly
        # ... process item ...
        queue.task_done()
```

### Critical Rule — One Sentinel Per Worker

Each worker pulls **one item at a time**. If you have 2 workers, you need 2 sentinels.

```python
# Two workers → two sentinels
await queue.put(None)
await queue.put(None)
```

```
# Without two sentinels:
Worker A pulls → None  ✅ breaks
Worker B pulls → ???   😱 waits forever, nothing left
```

### Sentinel + gather() Pattern

When using sentinels, you don't need `queue.join()` or `.cancel()`. Use `gather()` and let workers exit themselves.

```python
async def main():
    await producer(queue)         # Fill queue + put sentinels

    await asyncio.gather(
        worker("Agent A", queue),
        worker("Agent B", queue)
    )                             # gather() waits for both to finish naturally

    print("🏁 Done.")
```

---

## 4. asyncio.PriorityQueue

Processes items in **priority order — lowest number first**.

```python
queue = asyncio.PriorityQueue()

# Items are tuples: (priority_number, data)
await queue.put((1, "critical task"))   # Comes out first
await queue.put((3, "low task"))        # Comes out last
await queue.put((2, "normal task"))     # Comes out middle
```

### Tuple Unpacking

Always unpack immediately after `get()`:

```python
item = await queue.get()
priority, name = item     # Unpack the tuple

# Or in one line:
priority, name = await queue.get()
```

> ⚠️ If you check `if item is None` without unpacking first — it will **never trigger**. A tuple `(6, None)` is never equal to `None`. Unpack first, then check the value.

```python
# ❌ Wrong — item is a tuple, never None
item = await queue.get()
if item is None:   # Never fires

# ✅ Correct — unpack first, check the value
priority, name = await queue.get()
if name is None:   # Works correctly
    queue.task_done()
    break
```

### Sentinel Priority in PriorityQueue

Sentinels need a priority number too. Use the **highest number** so they come out **after** all real items.

```python
# Real items have priorities 1-5
# Sentinel gets priority 6 — comes out last
await queue.put((6, None))
await queue.put((6, None))   # One per worker
```

### Full PriorityQueue Example

```python
import asyncio

queue = asyncio.PriorityQueue()

async def producer(queue):
    patients = [(1, "Alice"), (3, "Bob"), (2, "Charlie")]
    for priority, name in patients:
        await queue.put((priority, name))
        print(f"🏥 Registered: {name} (priority {priority})")
    await queue.put((9, None))   # Sentinel — highest priority number
    await queue.put((9, None))   # One per worker

async def doctor(name, queue):
    while True:
        priority, patient = await queue.get()   # Unpack immediately
        if patient is None:                     # Check the value, not the tuple
            queue.task_done()
            break
        print(f"🩺 [{name}] treating: {patient}...")
        await asyncio.sleep(1)
        print(f"✅ [{name}] done with: {patient}")
        queue.task_done()                       # Called for every get()

async def main():
    await producer(queue)
    await asyncio.gather(
        doctor("Dr. Smith", queue),
        doctor("Dr. Jones", queue)
    )
    print("🏁 All patients treated.")

asyncio.run(main())
```

---

## 5. Quick Reference — Queue Patterns

| Scenario | Pattern |
|---|---|
| One producer, one worker | `create_task()` + `queue.join()` + `.cancel()` |
| One producer, multiple workers | `create_task()` x N + `queue.join()` + `.cancel()` x N |
| Sentinel shutdown | `queue.put(None)` x N workers + `gather()` |
| Priority processing | `asyncio.PriorityQueue()` + tuple unpacking |

---

## 6. Common Mistakes

```python
# ❌ Awaiting create_task() — kills concurrency
task1 = await asyncio.create_task(worker(queue))

# ✅ Never await create_task()
task1 = asyncio.create_task(worker(queue))

# ❌ Forgetting await on queue.join()
queue.join()       # Skips past instantly

# ✅ Always await queue.join()
await queue.join()

# ❌ Checking tuple for None without unpacking
item = await queue.get()
if item is None:   # (6, None) != None — never fires

# ✅ Unpack first
priority, name = await queue.get()
if name is None:   # Correct

# ❌ Wrong number of sentinels
await queue.put(None)   # Only one — second worker waits forever

# ✅ One sentinel per worker
await queue.put(None)
await queue.put(None)
```

## 7. asyncio.Semaphore — Limiting Concurrency

A Semaphore is a bouncer. It lets only N coroutines through at a time.
Use it when you need concurrency but can't let everything run at once
(rate limits, resource caps, API throttling).

```python
import asyncio

semaphore = asyncio.Semaphore(3)  # Max 3 at a time

async def task(name):
    async with semaphore:          # Blocks if 3 are already inside
        print(f"{name} working...")
        await asyncio.sleep(1)
        print(f"{name} done")

async def main():
    tasks = [task(f"Worker {i}") for i in range(10)]
    await asyncio.gather(*tasks)   # 10 tasks, only 3 run at once

asyncio.run(main())
```

### Key Rules
- `asyncio.Semaphore(n)` — n is the max concurrent coroutines allowed
- `async with semaphore:` — acquires a slot on entry, releases on exit
- Create ONE semaphore, pass it into every coroutine that needs it
- When all n slots are taken, new coroutines wait at the `async with` line

### When to Use
| Use Semaphore when... | Example |
|---|---|
| External API has rate limits | Max 5 requests at once |
| Resource is expensive to run | Max 3 image generators |
| You want controlled throughput | Max 2 DB connections |

---

## 8. asyncio.Event — Signalling Between Coroutines

An Event is a green light. Coroutines wait for it to be set before
proceeding. One coroutine fires the signal, others react to it.

```python
import asyncio

event = asyncio.Event()

async def waiter(name):
    print(f"{name} waiting for signal...")
    await event.wait()             # Blocks here until event is set
    print(f"{name} got the signal!")

async def trigger():
    await asyncio.sleep(2)
    print("Firing signal!")
    event.set()                    # Releases ALL waiters at once

async def main():
    await asyncio.gather(
        waiter("A"),
        waiter("B"),
        trigger()
    )

asyncio.run(main())
```

### The 3 Event Methods
| Method | Does |
|---|---|
| `event.set()` | Sets the flag — releases ALL waiting coroutines |
| `event.wait()` | Blocks until flag is set |
| `event.clear()` | Resets the flag back to unset |

### Key Rules
- `event.set()` releases **every** coroutine waiting on it simultaneously
- `event.clear()` lets you reuse the event — reset it after firing
- Events don't carry data — they're just a signal (on/off)
- Multiple events = multiple gates (e.g. server_ready AND db_ready)

### Two-Event Pattern (Chained Gates)
```python
server_event = asyncio.Event()
db_event = asyncio.Event()

async def service(name, *events):
    for e in events:
        await e.wait()             # Wait for each gate in order
    print(f"{name} is ready!")

async def main():
    await asyncio.gather(
        service("API", server_event, db_event),
        boot_server(server_event),
        boot_db(db_event)
    )
```

---

## 9. asyncio.Lock — Protecting Shared State

A Lock ensures only ONE coroutine accesses shared data at a time.
Without it, two coroutines reading and writing the same variable
simultaneously causes race conditions — corrupted data.

```python
import asyncio

counter = 0
lock = asyncio.Lock()

async def increment(name):
    global counter
    async with lock:               # Only one coroutine inside at a time
        old = counter              # Read
        await asyncio.sleep(0.1)  # Simulate slow operation
        counter = old + 1          # Write
        print(f"{name}: {old} → {counter}")

async def main():
    await asyncio.gather(
        increment("A"),
        increment("B"),
        increment("C")
    )

asyncio.run(main())
```

### Key Rules
- Create ONE lock, pass it into every coroutine that touches shared data
- `async with lock:` — acquires on entry, releases on exit automatically
- Read AND write must both happen INSIDE the lock block
- If you read outside the lock, another coroutine can modify the data
  before you write — defeating the purpose

### Lock vs Semaphore
| | Lock | Semaphore |
|---|---|---|
| Allows | 1 coroutine at a time | N coroutines at a time |
| Use for | Protecting shared data | Limiting concurrency |
| Example | Bank account balance | API rate limiting |

### Common Mistake
```python
# ❌ Wrong — reading outside the lock
old = inventory[item]              # Unsafe read
async with lock:
    inventory[item] = old + amount # Another coroutine may have changed it

# ✅ Correct — read AND write inside the lock
async with lock:
    old = inventory[item]          # Safe read
    await asyncio.sleep(0.1)
    inventory[item] = old + amount # Safe write
```

---

## 10. asyncio.as_completed() — Results As They Arrive

`gather()` waits for ALL coroutines then gives you everything at once.
`as_completed()` gives you results ONE BY ONE as each finishes —
fastest first. Essential for real-time feedback and timeouts per task.

```python
import asyncio

async def fetch(name, delay):
    await asyncio.sleep(delay)
    return f"{name} done in {delay}s"

async def main():
    tasks = [
        fetch("slow", 3),
        fetch("fast", 1),
        fetch("medium", 2)
    ]

    for coro in asyncio.as_completed(tasks):   # Iterate as they finish
        result = await coro                     # Await the next completed one
        print(result)

asyncio.run(main())
# Output order: fast → medium → slow (completion order, not creation order)
```

### gather() vs as_completed()
| | gather() | as_completed() |
|---|---|---|
| Returns | All results at once | One result at a time |
| Order | Creation order | Completion order (fastest first) |
| Use when | You need everything before proceeding | You want real-time feedback |
| Pattern | `results = await gather(...)` | `for coro in as_completed(tasks):` |

### Handling Errors Per Task
```python
for coro in asyncio.as_completed(tasks):
    try:
        result = await coro
        print(f"✅ {result}")
    except asyncio.TimeoutError as e:
        print(f"❌ {e} timed out")
```

### Passing Error Context via Exception
When a coroutine raises an exception, return values don't exist in the
except block. Pass context INTO the exception so you can use it there.

```python
# ❌ Wrong — result doesn't exist if exception was raised
except asyncio.TimeoutError:
    print(f"❌ {result} timed out")   # NameError — result never assigned

# ✅ Correct — pass server name into the exception
async def ping(server, delay):
    if delay > 3:
        raise asyncio.TimeoutError(server)   # Name travels with exception

except asyncio.TimeoutError as e:
    print(f"❌ {e} timed out")               # e IS the server name
```

### Key Rules
- Takes a **list** of coroutines (not tasks)
- Loop with `for coro in asyncio.as_completed(tasks):`
- Always `await` inside the loop: `result = await coro`
- Use a counter before the loop to track position (place 1, 2, 3...)
- Wrap `await coro` in try/except for per-task error handling