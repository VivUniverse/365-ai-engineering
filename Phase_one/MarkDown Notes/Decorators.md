# 365 Days of AI Engineering
## Phase 1 - Advanced Python
### Topic 1: Decorators

---

## 📌 What is a Decorator?
A decorator is a **function that wraps another function** to add extra behavior.
It lets you modify what a function does WITHOUT changing its actual code.

---

## 📌 Core Concept — Functions are Objects
In Python, functions are objects. You can store them in variables and pass them around.

```python
def greet():
    print("Hello World")

say_hello = greet   # storing the function in a variable (NOT calling it)
say_hello()         # NOW calling it with ()
```

**Key rule:**
- Without `()` → you are REFERENCING the function (holding the remote)
- With `()` → you are CALLING the function (pressing the button)

**Proof:**
```python
print(say_hello)    # <function greet at 0x...> ← memory address
print(say_hello())  # Hello World               ← actually runs it
```

---

## 📌 Every Function Returns Something
If you don't specify a return value, Python returns `None` automatically.

```python
def greet():
    print("Hello World")
    # implicitly returns None

print(greet())  
# Hello World  ← function runs
# None         ← return value printed
```

---

## 📌 How a Decorator Works — Step by Step

```python
def shout(func):          # takes a function as argument
    def wrapper():        # defines a new wrapper function
        print("BEFORE the function runs!")
        func()            # calls the original function
        print("AFTER the function runs!")
    return wrapper        # returns wrapper WITHOUT calling it
```

**Using it manually:**
```python
def greet():
    print("Hello World")

greet = shout(greet)  # wrapping greet inside shout
greet()               # calling the wrapped version
```

**Output:**
```
BEFORE the function runs!
Hello World
AFTER the function runs!
```

---

## 📌 The @ Syntax (Syntactic Sugar)
The `@` symbol is just a cleaner way of writing the manual wrapping.

These two are **100% identical:**

```python
# Manual way
greet = shout(greet)

# @ way
@shout
def greet():
    print("Hello World")
```

**Key rule:** `@decorator` only applies to the function **directly beneath it.**

```python
@shout
def greet():
    print("Hello!")    # ✅ shout applies here

def bye():
    print("Goodbye!") # ❌ shout does NOT apply here
```

---

## 📌 Critical Mistake to Avoid
```python
return wrapper()   # ❌ WRONG — calls wrapper immediately and returns result
return wrapper     # ✅ CORRECT — returns the function itself to be called later
```

---

## 📌 Decorators with Arguments — *args and **kwargs
When the function you're decorating takes arguments, your wrapper must too.

```python
def announce(func):
    def wrapper(*args, **kwargs):       # accepts ANY arguments
        print("📢 Calling the function...")
        func(*args, **kwargs)           # passes them to original function
        print("📢 Function complete!")
    return wrapper

@announce
def add(a, b):
    print(f"Result: {a + b}")

add(3, 4)
```

**Output:**
```
📢 Calling the function...
Result: 7
📢 Function complete!
```

**Key rule:**
- `*args` → catches any number of positional arguments
- `**kwargs` → catches any number of keyword arguments
- Always pass them into `func()` so the original function gets them

---

## 📌 Decorators with Logic (Real World Pattern)
Decorators can contain ANY logic — if/else, loops, anything.

```python
def auth_check(func):
    def wrapper(is_logged_in):
        if is_logged_in:
            func()
        else:
            print("⛔ Access Denied. Please log in.")
    return wrapper

@auth_check
def view_dashboard():
    print("🎉 Welcome to your Dashboard!")

view_dashboard(True)    # ✅ runs the function
view_dashboard(False)   # ⛔ blocks access
```

**Output:**
```
🎉 Welcome to your Dashboard!
⛔ Access Denied. Please log in.
```

This exact pattern is used in **real web apps** to protect routes and dashboards.

---

## 📌 Real World Uses of Decorators
| Decorator | Where You'll See It |
|-----------|-------------------|
| `@app.route("/home")` | Flask / FastAPI routing |
| `@torch.no_grad()` | PyTorch — disabling gradient tracking |
| `@staticmethod` | Python classes |
| `@auth_check` | Authentication & authorization |
| `@timer` | Performance measurement |
| `@retry` | Auto-retrying failed API calls |

---

## ✅ Decorator Checklist
- [ ] Function stored in variable without `()` = reference only
- [ ] Function stored in variable with `()` = calling it immediately
- [ ] `return wrapper` NOT `return wrapper()`
- [ ] Use `*args, **kwargs` when wrapping functions with arguments
- [ ] `@decorator` only applies to the function directly below it
- [ ] `@decorator` is identical to `func = decorator(func)`

---

## 📌 Summary
```
Decorator = a function that wraps another function
@ syntax  = shortcut for func = decorator(func)
*args     = catches positional arguments
**kwargs  = catches keyword arguments
Use cases = auth, logging, timing, routing, retrying
```

---
*Phase 1 — Topic 1: Decorators COMPLETE ✅*
*Next Topic: Generators ⬜*
