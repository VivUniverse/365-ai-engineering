"""
Time Complexity: O(n)

This program goes over a csv file and uses the group_by method to create a specific bucket and then uses the .agg method to get the mean of the salaries and retuns result.
"""

import polars as pl

def department_salary_averages():
    df = pl.read_csv("employees.csv")
    result = df.group_by("department").agg(pl.col("salary").mean())

    return result

print(department_salary_averages())
