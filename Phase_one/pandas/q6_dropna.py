import pandas as pd

def clean_df():
    values = [
        {"name": "Alice",   "age": 25,  "city": "Austin",  "score": 88},
        {"name": "Bob",     "age": None,"city": "Dallas",  "score": 74},
        {"name": "Carlos",  "age": 30,  "city": None,      "score": 95},
        {"name": "Diana",   "age": 28,  "city": "Houston", "score": None},
    ]

    df = pd.DataFrame(values)
    clean_df = df.dropna()

    print(df)
    print()
    print(clean_df)


clean_df()

