import pandas as pd

students = [
    {"name": "Alice", "age": 28, "grade": "A"},
    {"name": "Bob", "age": 34, "grade": "B"},
    {"name": "Charlie", "age": 22, "grade": "A"},
    {"name": "Diana", "age": 29, "grade": "C"},
    {"name": "Eve", "age": 25, "grade": "B"}
]


df = pd.DataFrame(students)
print(df.head(3))
print(df.shape)
print(df.columns)
print(df.dtypes)
print(df.tail(3))
