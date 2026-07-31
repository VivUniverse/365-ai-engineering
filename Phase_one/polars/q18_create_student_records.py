"""
Time Complexity: O(n)

This function iterates over a dictionary and a list which is a value representing a certain key in the dictionary using a specific method from the Polars library.
"""

import polars as pl

def create_student_records():

    records = {
        "name": ["Priya", "Malik", "Sofia", "Deshawn"],
        "age": [20, 22, 21, 23],
        "gpa": [3.8, 3.4, 3.9, 3.6]
    }

    df = pl.DataFrame(records)

    print(df)

create_student_records()
