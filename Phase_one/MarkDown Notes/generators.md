# Generators — Complete Notes
## 365 Days of AI Engineering | Phase 1 — Advanced Python

---

## What is a Generator?

A generator is a special iterator object that does the minimum work only when asked. Unlike lists, it doesn't compute everything upfront — it produces values one at a time, on demand.

---

## `yield` vs `return`

| `return` | `yield` |
|----------|---------|
| Gives everything at once | Gives ONE value at a time |
| Function is done after | Pauses and remembers its place |
| Cannot resume | Resumes when `next()` is called |

---

## `next()`

- Used to manually ask the generator for the next value
- Each call resumes the function from where it paused

```python
def my_generator():
    yield 1
    yield 2
    yield 3

gen = my_generator()
print(next(gen))  # 1
print(next(gen))  # 2
print(next(gen))  # 3
```

---

## Basic Syntax

```python
def my_generator():
    for i in range(1, 6):
        yield i

result = my_generator()
print(next(result))  # 1
print(next(result))  # 2
```

---

## `for` Loops with Generators

- `for` loops call `next()` automatically behind the scenes
- Cleanest way to iterate through a generator

```python
def my_generator():
    for i in range(1, 6):
        yield i

for value in my_generator():
    print(value)
```

---

## Generator Exhaustion

- Generators can only be looped over ONCE
- After exhaustion they are empty — no values left
- To reuse — call the generator function again to create a fresh generator object

```python
gen = my_generator()
for value in gen:
    print(value)  # works fine

for value in gen:
    print(value)  # prints nothing — exhausted!

gen = my_generator()  # fresh generator
```

---

## Generators with Conditions

- You can use `if` statements inside generators to filter what gets yielded
- `range()` step is efficient for simple patterns
- `if` conditions are more flexible for complex filtering

```python
def even_numbers(limit):
    for i in range(limit):
        if i % 2 == 0:
            yield i

for num in even_numbers(10):
    print(num)  # 0, 2, 4, 6, 8
```

---

## Infinite Generators

- Use `while True` inside a generator for infinite sequences
- NEVER loop over an infinite generator with just a `for` loop
- Use `for i in range(n): print(next(generator))` to limit output

```python
def infinite_counter():
    num = 0
    while True:
        yield num
        num += 1

counter = infinite_counter()
for i in range(5):
    print(next(counter))  # 0, 1, 2, 3, 4
```

---

## Multiple `yield` Statements

- `yield` can appear multiple times anywhere in a function
- Each `yield` is its own pause point
- No loop needed — yields execute top to bottom

```python
def three_values():
    yield "first"
    yield "second"
    yield "third"

gen = three_values()
print(next(gen))  # first
print(next(gen))  # second
print(next(gen))  # third
```

---

## `continue` vs `yield`

| `continue` | `yield` |
|------------|---------|
| Skips current loop iteration | Pauses entire function |
| Stays inside the function | Returns value to caller |
| Does not return a value | Waits for `next()` |

---

## Passing Generators Into Functions

- Generator functions are defined with `def` + `yield`
- Calling a generator function returns a generator object
- Generator objects can be passed into regular functions
- Regular functions can loop over generators directly

```python
def my_generator():
    for i in range(1, 6):
        yield i

def print_values(gen):
    for value in gen:
        print(value)

print_values(my_generator())
```

---

## Chaining Generators

- You can loop over a generator inside another generator and yield each value
- `yield from` is the Pythonic shortcut for this pattern
- `yield from` works with any iterable — not just generators

```python
def first_five():
    for i in range(1, 6):
        yield i

def second_five():
    for i in range(6, 11):
        yield i

# Long way
def all_ten_long(first, second):
    for i in first:
        yield i
    for i in second:
        yield i

# Clean Pythonic way
def all_ten(first, second):
    yield from first
    yield from second

for num in all_ten(first_five(), second_five()):
    print(num)  # 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
```

---

## Generator Expressions

- One liner generator using `()` instead of `[]`
- Syntax: `(expression for item in iterable)`
- No `def` or `yield` needed

```python
# List comprehension — stores everything in memory
squares_list = [x ** 2 for x in range(10)]

# Generator expression — computes on demand
squares_gen = (x ** 2 for x in range(10))

for value in squares_gen:
    print(value)
```

---

## Generator vs List Memory

| | List | Generator |
|-|------|-----------|
| Storage | Stores ALL values immediately | Stores NOTHING — computes on demand |
| 1 million numbers | ~8MB | ~200 bytes |
| Speed | Fast to access | Slightly slower per item |
| Reusable | Yes | No — exhausts after one loop |

**Use generators for:**
- Large data files
- Streams and pipelines
- Real time data
- When you don't need all values at once

---

## Real World File Reading

- Use `with` inside the generator to open the file safely
- Automatically closes the file even if something crashes
- `.strip()` removes extra spaces and newline characters

```python
def read_file(file_name):
    with open(file_name, "r") as file:
        for item in file:
            yield item.strip()

# Loop through all lines
for line in read_file("big_file.txt"):
    print(line)

# Using next() manually
input_file = read_file("big_file.txt")
print(next(input_file))  # first line
print(next(input_file))  # second line
```

---

## Generator with a Running Total

- Initialize counter/total to `0` BEFORE the loop
- Update it BEFORE yielding

```python
def accumulator():
    numbers = [10, 20, 30, 40]
    running_total = 0
    for num in numbers:
        running_total += num
        yield running_total

for total in accumulator():
    print(total)  # 10, 30, 60, 100
```

---

## Tuple Unpacking in a `for` Loop

- When a generator yields multiple values they come back as a tuple
- You can unpack them directly in the `for` loop
- Works with ANY iterable that contains sequences — not just dictionaries

```python
def read_file_with_numbers(file_name):
    line_num = 0
    with open(file_name, "r") as file:
        for item in file:
            line_num += 1
            yield line_num, item.strip()

# Tuple unpacking directly in the for loop
for line_num, line_content in read_file_with_numbers("big_file.txt"):
    print(line_num, "-", line_content)
```

---

## Real World Use Cases

| Use Case | Why Generators? |
|----------|----------------|
| Processing a 500 page PDF line by line | Constant memory regardless of size |
| Streaming LLM responses token by token | One token at a time on demand |
| Reading millions of rows from a database | Never loads everything at once |
| Handling real time data pipelines | Infinite sequences with `while True` |
