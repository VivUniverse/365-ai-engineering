"""
Time Complexity: O(n)

This program is in charge of iterating over a data and displaying console outputs; uses the Polars library.
"""

import polars as pl

def select_student_data():
    data = {
        "name": ["Priya", "Malik", "Sofia", "Deshawn"],
        "age": [20, 22, 21, 23],
        "gpa": [3.8, 3.4, 3.9, 3.6]
    }
    df = pl.DataFrame(data)

    print(df["gpa"])
    print(df.select(["name", "age"]))

select_student_data()
