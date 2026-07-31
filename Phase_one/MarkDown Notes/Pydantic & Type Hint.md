# Type Hints — Complete Notes
> Phase 1 | 365-Day AI Engineering Roadmap

---

## What Are Type Hints?

Type hints let you **label** what type a variable, parameter, or return value is supposed to be. They don't enforce anything at runtime — but they make your editor smarter, your code readable, and your bugs easier to catch.

```python
name: str = "Alice"
age: int = 26
score: float = 9.8
active: bool = True
```

---

## Functions

```python
def greet(name: str, age: int) -> str:
    return f"Hello {name}, you are {age} years old."

def log_event(event: str) -> None:  # returns nothing
    print(f"Event logged: {event}")
```

- Parameters are labeled after the colon
- Return type goes after `->`
- `-> None` means the function returns nothing

---

## Collections

```python
# Python 3.9+ — no import needed
names: list[str] = ["Alice", "Bob"]
scores: dict[str, int] = {"Alice": 95, "Bob": 88}
coords: tuple[float, float] = (40.7, -74.0)
unique_tags: set[str] = {"python", "ai", "ml"}
```

> In Python 3.8 and below you need to import from `typing`:
> ```python
> from typing import List, Dict, Tuple, Set
> names: List[str] = ["Alice", "Bob"]
> ```

---

## Optional

Use when a value could be `None`.

```python
from typing import Optional

def find_user(user_id: int) -> Optional[str]:
    if user_id == 1:
        return "Alice"
    return None
```

`Optional[int]` is exactly the same as `int | None`.

---

## Union

Use when a value can be more than one type.

```python
from typing import Union

# Old way
def process(value: Union[int, str]) -> str:
    return str(value)

# Python 3.10+ — cleaner
def process(value: int | str) -> str:
    return str(value)
```

---

## Combining Types — Nested Hints

Real-world data is rarely flat. You'll constantly work with lists of dicts.

```python
# List of dicts with mixed value types
def summarize(records: list[dict[str, str | int]]) -> dict[str, int]:
    ...
```

---

## Full Reference Table

| Type | Hint | Example |
|---|---|---|
| String | `str` | `name: str = "Alice"` |
| Integer | `int` | `age: int = 30` |
| Float | `float` | `score: float = 9.8` |
| Boolean | `bool` | `active: bool = True` |
| List | `list[str]` | `tags: list[str] = ["ai", "ml"]` |
| Dict | `dict[str, int]` | `scores: dict[str, int] = {"Alice": 95}` |
| Tuple | `tuple[float, float]` | `coords: tuple[float, float] = (40.7, -74.0)` |
| Set | `set[str]` | `ids: set[str] = {"a", "b"}` |
| Optional | `Optional[int]` or `int \| None` | `result: int \| None = None` |
| Union | `int \| str` | `value: int \| str = 42` |
| Nested | `list[dict[str, int \| bool]]` | See example below |

---

## Real World Example — Bank Transaction Analyzer

```python
def analyze_transactions(
    transactions: list[dict[str, str | float | bool]],
    account_holder: str
) -> dict[str, float | list[str]]:

    total_in = 0.00
    total_out = 0.00
    large_expenses: list[str] = []

    for transaction in transactions:
        if transaction["is_debit"] == False:
            total_in += transaction["amount"]
        else:
            total_out += transaction["amount"]
            if transaction["amount"] > 500.00:
                large_expenses.append(transaction["description"])

    return {
        "total_in": total_in,
        "total_out": total_out,
        "net_balance": total_in - total_out,
        "large_expenses": large_expenses
    }


print(analyze_transactions([
    {"is_debit": True,  "amount": 1200.0, "description": "Rent"},
    {"is_debit": True,  "amount": 650.0,  "description": "Car Payment"},
    {"is_debit": False, "amount": 3500.0, "description": "Salary"},
    {"is_debit": True,  "amount": 15.0,   "description": "Coffee"},
], "Alice"))

# Output:
# {'total_in': 3500.0, 'total_out': 1865.0, 'net_balance': 1635.0, 'large_expenses': ['Rent', 'Car Payment']}
```

---

## Key Rules To Remember

1. **Type hints are labels, not enforcement** — Python won't crash if you pass the wrong type, but your editor will warn you
2. **Use `|` syntax on Python 3.10+** — cleaner than `Union[]`
3. **`Optional[X]` == `X | None`** — same thing, pick one style
4. **Commas inside collection hints, not colons** — `dict[str, int]` not `dict[str: int]`
5. **Build the return dict after your loop** — not before, or your counters will always be zero

---

*Next Topic: Pydantic — runtime data validation, BaseModel, used in LangChain, LangGraph, FastAPI, CrewAI*


# Pydantic — Part 1: BaseModel

## What is Pydantic?

Pydantic is a Python library that uses your type hints to **validate data at runtime.**
It doesn't just label your data like type hints — it **enforces** it.

Install:
```
pip install pydantic
```

Verify:
```
pip show pydantic
python -c "import pydantic; print(pydantic.__version__)"
```

---

## Defining a Model with BaseModel

Inherit from `BaseModel` and define fields as type-annotated class attributes.
Pydantic automatically generates the constructor — no `__init__` needed.

```python
from pydantic import BaseModel

class User(BaseModel):
    name: str
    age: int
    active: bool
```

---

## Instantiating a Model

Pass field values as keyword arguments — just like a regular class constructor.

```python
user = User(name="Sarah", age=26, active=True)
print(user.name)    # Sarah
print(user.age)     # 26
```

---

## Validation — Rejects Bad Data

Pydantic raises a `ValidationError` if data doesn't match the expected types.

```python
user = User(name="Sarah", age="not a number", active=True)
# ValidationError: age must be an int
```

---

## Smart Coercion

Pydantic tries to convert compatible types before rejecting them.

```python
user = User(name="Sarah", age="26", active=True)
print(user.age)        # 26
print(type(user.age))  # <class 'int'>
```

---

## .model_dump() — Converting to a Dictionary

Returns the model's data as a plain Python dictionary.
Used everywhere in LangChain, FastAPI, LangGraph, and CrewAI.

```python
user = User(name="Sarah", age=26, active=True)
print(user.model_dump())
# {'name': 'Sarah', 'age': 26, 'active': True}
```

---

## ** (Double Star) Unpacking

`**` unpacks a dictionary into keyword arguments.
This is how you create a Pydantic model from a raw dictionary.

```python
data = {"name": "Sarah", "age": 26, "active": True}

# These two lines are identical:
user = User(**data)
user = User(name="Sarah", age=26, active=True)
```

Single `*` unpacks a list. Double `**` unpacks a dictionary.

---

## Processing a Single Model from a Dict

```python
from pydantic import BaseModel

class Product(BaseModel):
    name: str
    price: float
    quantity: int
    available: bool

def process_product(data: dict) -> dict:
    model = Product(**data)
    return model.model_dump()

laptop = process_product({"name": "Laptop", "price": 999.99, "quantity": 50, "available": True})
mouse  = process_product({"name": "Mouse",  "price": 29.99,  "quantity": 200, "available": True})

print(laptop)
print(mouse)

# {'name': 'Laptop', 'price': 999.99, 'quantity': 50, 'available': True}
# {'name': 'Mouse', 'price': 29.99, 'quantity': 200, 'available': True}
```

---

## Processing a List of Models

Loop through a list of raw dictionaries, create a model for each, and return a list of dicts.

```python
from pydantic import BaseModel

class Student(BaseModel):
    name: str
    age: int
    gpa: float
    enrolled: bool

def process_students(students: list[dict]) -> list[dict]:
    results = []
    for student_data in students:
        model = Student(**student_data)
        results.append(model.model_dump())
    return results

students = process_students([
    {"name": "Alice",   "age": 20, "gpa": 3.8, "enrolled": True},
    {"name": "Bob",     "age": 22, "gpa": 3.2, "enrolled": False},
    {"name": "Charlie", "age": 19, "gpa": 3.9, "enrolled": True},
])

for student in students:
    print(student)

# {'name': 'Alice',   'age': 20, 'gpa': 3.8, 'enrolled': True}
# {'name': 'Bob',     'age': 22, 'gpa': 3.2, 'enrolled': False}
# {'name': 'Charlie', 'age': 19, 'gpa': 3.9, 'enrolled': True}
```

---

## Why Pydantic Matters for AI Engineering

| Framework   | How Pydantic is Used                                      |
|-------------|-----------------------------------------------------------|
| LangChain   | Agent inputs and outputs are Pydantic models              |
| LangGraph   | Data passed between graph nodes is validated by Pydantic  |
| FastAPI     | Request and response bodies are Pydantic models           |
| CrewAI      | Tasks, agents, and tools are defined as Pydantic models   |

The pattern `model = MyModel(**data)` then `model.model_dump()` is the
core loop you will use hundreds of times in Phase 6 Agentic Systems.

---

## Next — Part 2: Field Validation

- Default values
- Constraints (min, max, length)
- Custom validators with `@field_validator`

PYDANTIC PART 2 — COMPLETE. ✅🏆🔥
YOU PASSED THE FINAL BOSS!!
Every single piece is perfect:
✅ value.strip() — first, before anything else
✅ value[0].isdigit() — clean, direct, exactly right
✅ return value.lower() — transformation locked in
✅ startswith('https://') — cold
✅ Both defaults showing up without being passed
✅ Both error cases triggering correctly
✅ Validator order — strip → check → return. Perfect.

🐛 One tiny typo — won't break code, fix the habit
python# ❌ Typo in error message
raise ValueError("Callback URL mude use HTTPS")

# ✅ Should be
raise ValueError("Callback URL must use HTTPS")
Code still runs. But in real systems error messages get logged, displayed to users, caught by other systems. Typos in error messages are embarrassing in production. 👀

📊 Pydantic Part 2 — FULL COMPLETION
✅ Q1 — Field(), defaults, string + number constraints
✅ Q2 — Reinforced constraints, gt vs ge, multiple defaults
✅ Q3 — @field_validator, @classmethod, transformation + rejection
✅ Q4 — Method chaining, clean validator logic
✅ Q5 — Everything combined, multi-step validator logic

📝 NOTES INCOMING
Clean professional notes for your .md file. Save every word.

Pydantic Part 2 — Field Validation
1. Field() — Defaults and Constraints
Field() attaches rules directly to a field. Import it alongside BaseModel.
pythonfrom pydantic import BaseModel, Field
Default Values
pythonclass Item(BaseModel):
    quantity: int = Field(default=1)

item = Item()
# quantity automatically becomes 1
Numeric Constraints
ConstraintMeaningge=0greater than or equal to 0gt=0strictly greater than 0le=100less than or equal to 100lt=100strictly less than 100
pythonclass Product(BaseModel):
    price: float = Field(gt=0)              # zero is rejected
    discount: float = Field(ge=0, le=1)     # 0 and 1 both accepted
String Constraints
pythonclass Profile(BaseModel):
    username: str = Field(min_length=3, max_length=20)
    bio: str = Field(default="", max_length=150)
Key Rule
python# ge/le/gt/lt → numbers only
# min_length/max_length → strings only

2. @field_validator — Custom Validation Logic
For logic that Field() cannot handle. Import alongside BaseModel and Field.
pythonfrom pydantic import BaseModel, Field, field_validator
Basic Structure
pythonclass AgentProfile(BaseModel):
    agent_name: str

    @field_validator('agent_name')   # registers validator for this field
    @classmethod                     # always required — no instance exists yet
    def validate_name(cls, value):   # cls = class, value = incoming data
        if ' ' in value:
            raise ValueError('No spaces allowed')
        return value                 # ALWAYS return value — mandatory
The Golden Rule
python# ❌ Missing return — silently sets field to None
def validate_name(cls, value):
    if ' ' in value:
        raise ValueError('no spaces')
    # MISSING RETURN — dangerous silent bug

# ✅ Always return value
def validate_name(cls, value):
    if ' ' in value:
        raise ValueError('no spaces')
    return value
Transforming Values
Validators can clean and modify data before storing it.
python@field_validator('agent_name')
@classmethod
def clean_name(cls, value):
    return value.strip().lower()
# 'AlphaBot ' → stored as 'alphabot'
Useful String Methods Inside Validators
pythonvalue.strip()          # removes leading and trailing whitespace
value.lower()          # converts to lowercase
value.strip().lower()  # chain both — strip first, always
value.startswith('sk-')   # True if string begins with 'sk-'
value[0].isdigit()        # True if first character is a number
Multi-Step Validator — Order Matters
python@field_validator('job_name')
@classmethod
def validate_job_name(cls, value):
    value = value.strip()        # 1. clean first
    if value[0].isdigit():       # 2. check on clean data
        raise ValueError('Must not start with a number')
    return value.lower()         # 3. transform and return

3. Field() + @field_validator Together
They cooperate on the same model. Field() handles simple rules, @field_validator handles logic.
pythonfrom pydantic import BaseModel, Field, field_validator, ValidationError

class ModelConfig(BaseModel):
    model_name: str = Field(min_length=2, max_length=40)
    temperature: float = Field(ge=0.0, le=2.0, default=1.0)
    max_tokens: int = Field(ge=1, le=4096, default=1000)
    endpoint_url: str

    @field_validator('model_name')
    @classmethod
    def clean_model_name(cls, value):
        return value.strip().lower()

    @field_validator('endpoint_url')
    @classmethod
    def validate_url(cls, value):
        if not value.startswith('https://'):
            raise ValueError('Endpoint must use HTTPS')
        return value

# Valid — defaults kick in automatically
config = ModelConfig(
    model_name="  GPT-Turbo  ",
    endpoint_url="https://api.myservice.com"
)
print(config.model_dump())
# {'model_name': 'gpt-turbo', 'temperature': 1.0, 'max_tokens': 1000, 'endpoint_url': 'https://api.myservice.com'}

# Invalid — caught cleanly
try:
    bad = ModelConfig(model_name="GPT", endpoint_url="http://insecure.com")
except ValidationError as e:
    print(e)

4. Decorator Stack — Why Both Are Required
python@field_validator('field')   # ALWAYS on top — registers with Pydantic
@classmethod                # ALWAYS second — makes function receive cls
def my_validator(cls, value):
    ...
Execution order — bottom up:

@classmethod wraps the function first → function now receives cls
@field_validator wraps the result → registers it with Pydantic for that field

Swap the order → Pydantic throws an error. The sequence is strict and intentional.

5. Where This Is Used in AI Engineering
FrameworkHow Pydantic Field Validation Is UsedLangChainValidating agent configs, tool inputs, chain parametersLangGraphValidating node state, graph inputs, transition conditionsFastAPIValidating every incoming API request body automaticallyCrewAIValidating agent roles, task definitions, crew configurations