import pandas as pd

students = [
    {"name": "Alice", "age": 28, "grade": "A"},
    {"name": "Bob", "age": 34, "grade": "B"},
    {"name": "Charlie", "age": 22, "grade": "A"},
    {"name": "Diana", "age": 29, "grade": "C"},
    {"name": "Eve", "age": 25, "grade": "B"}
]

df = pd.DataFrame(students)

print(df["name"]) # series
print(df[["name", "grade"]]) # data frame
print(df.iloc[2])
print(df.iloc[1: 3])
