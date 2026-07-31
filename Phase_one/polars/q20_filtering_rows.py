"""
Time Complexity: O(n)

This program uses the Polars library and iterares over a data and displays the filtered console output.
"""

import polars as pl

def filtering_rows():
    data = {
        "name": ["Priya", "Malik", "Sofia", "Deshawn"],
        "age": [20, 22, 21, 23],
        "gpa": [3.8, 3.4, 3.9, 3.6]
    }
    df = pl.DataFrame(data)

    print((df.filter(pl.col("gpa") > 3.5)))
    print(df.filter((pl.col("age") > 20) & (pl.col("gpa") > 3.5)))

filtering_rows()
