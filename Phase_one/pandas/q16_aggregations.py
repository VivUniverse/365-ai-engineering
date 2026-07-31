"""
Time Complexity: O(n)

This program internally iterates over a dataset and diplays its aggrgations and groups by aggregations.
"""


import pandas as pd

students = [
    {"name": "Alice", "grade": "A", "score": 90},
    {"name": "Bob", "grade": "B", "score": 83},
    {"name": "Charlie", "grade": "C", "score": 79},
    {"name": "Hanna", "grade": "A", "score": 97},
    {"name": "Nova", "grade": "A", "score": 92},
    {"name": "Pixels", "grade": "B", "score": 89}
]

df = pd.DataFrame(students)

print(df.describe())
print(df["score"].agg(["mean", "max", "min"]))
print(df.groupby("grade")["score"].agg(["mean", "max"]))
