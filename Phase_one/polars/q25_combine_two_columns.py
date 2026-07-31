"""
Time Complexity: O(n)

This progrm reads the contents from a csv file and creates an expression where it adds two colums together one is a bonus column and the other is a salary column, changes its name using the alias method, and later hands the expression to the select method which creates a new data frame and displays it on the console.
"""

import polars as pl

def combine_expression():
    df = pl.read_csv("employees.csv")
    expression = (pl.col("salary") + pl.col("bonus")).alias("total_compensation")
    result = df.select(expression)

    print(result)

combine_expression()
