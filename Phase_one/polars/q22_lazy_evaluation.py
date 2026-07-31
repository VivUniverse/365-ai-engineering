"""
Time Complexity: O(n)

This program uses lazy evaluation as oppsed to egar evaluation and checks for employees who earns more than 60000 a year, builds a plan as to how may it display the output and displays it on the console using methods from the Polars library.
"""

import polars as pl

def lazy_load_and_filter():
    result = pl.scan_csv("employees.csv").filter(pl.col("salary") > 60000).collect()

    return result


print(lazy_load_and_filter())

