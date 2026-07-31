"""
Time Complexity: O(n)

This program uses lazy evaluation as oppsed to egar evaulation and displays a certain filtered console output using chained methods from the Polars library.
"""

import polars as pl

def inspect_before_collect():
    lazyframe = pl.scan_csv("employees.csv").filter(pl.col("salary") > 60000)
    print(lazyframe)
    print(lazyframe.collect())


inspect_before_collect()
