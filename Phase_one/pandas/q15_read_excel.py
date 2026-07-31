
"""
Time Complexity: O(n)

This program reads from an excel file and displays it on the console along side its shape.
"""

import pandas as pd

excel_df = pd.read_excel("students_cleaned.xlsx")

print(excel_df)
print(excel_df.shape)

