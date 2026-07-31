import pandas as pd

def missing_values():
    values = [
        {"name": "Alice",   "age": 25,  "city": "Austin",  "score": 88},
        {"name": "Bob",     "age": None,"city": "Dallas",  "score": 74},
        {"name": "Carlos",  "age": 30,  "city": None,      "score": 95},
        {"name": "Diana",   "age": 28,  "city": "Houston", "score": None},
    ]

    df = pd.DataFrame(values)

    print(df)
    print(df.isnull())
    print(df.isnull().sum())


missing_values()
