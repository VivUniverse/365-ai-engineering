"""
Time Complexity: O(n)

This program uses expression that references the values from my salary's column and then multiplies it by 1.10 and uses the .alias() to rename so we do not get a random name and when the expressions gets handed to the select method a new dataframe gets created and returned with 1 column and 3 rows.
"""

import polars as pl

def first_expression():
    df = pl.read_csv("employees.csv")
    expression = (pl.col("salary") * 1.10).alias("raised_salary")
    result = df.select(expression)
    print(result)



first_expression()
