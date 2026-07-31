"""
Time Complexity: O(n)

This program filters a csv file and only displays employees who earn more than 60000 dollars a year and creates a new csv file to store those values in.
"""

import polars as pl

def read_filter_and_save():
    df = pl.read_csv("employees.csv")
    result = df.filter(pl.col("salary") > 60000)
    result.write_csv("high_earners.csv")

    return result

print(read_filter_and_save())
