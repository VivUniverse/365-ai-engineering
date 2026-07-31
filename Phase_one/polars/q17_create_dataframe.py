
"""
Time Complexity: O(n)

This function uses a method from the Polars library that iterates over a list of data and displays it on the console.
"""

import polars as pl


def create_dataframe():
    data = [
        {"name": "Alex", "age": 21, "major": "Computer Science"},
        {"name": "Jordan", "age": 23, "major": "Data Science"},
        {"name": "Casey", "age": 22, "major": "Statistics"}
    ]

    df = pl.DataFrame(data)
    print(df)

create_dataframe()
