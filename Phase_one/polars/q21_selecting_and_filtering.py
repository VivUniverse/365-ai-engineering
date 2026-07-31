"""
Time Complexity: O(n)

This program is in charge of iterating over a data and displaying specific console outputs using methods from the Polars library.
"""

import polars as pl


def select_and_filter():
    data = {
        "name": ["Alice", "Bob", "Charlie", "Steve", "Hanna"],
        "department": ["Marketing", "Engineering", "Medical", "Produces", "AI Engineering"],
        "salary": [69000, 125000, 98000, 50000, 213000],
        "years_exprience": [2, 5, 3, 2, 3]
    }

    df = pl.DataFrame(data)

    print(df["name"])
    print(df.select(["name", "salary"]))
    print(df.filter(pl.col("years_exprience") > 3))
    print(df.filter((pl.col("years_exprience") > 3) & (pl.col("salary") > 70000)))


select_and_filter()
