
"""
Time Complexity: O(n)

Reads every row in the csv file once.
"""
import pandas as pd

with open("students.csv", "w") as data:
    data.write("Name,Age,Score,Grade\n")   # header
    data.write("Alice,22,90,A\n")          # student 1
    data.write("Hanna,54,68,C\n")          # student 2
    data.write("Nova,,87,B\n")             # student 3 — Age missing
    data.write("Charlie,26,44,F\n")        # student 4
    data.write("Bob,23,100,\n")            # student 5 — Grade missing


df = pd.read_csv("students.csv")

print(df)
print(df.isnull().sum())

cleaned_df = df.dropna()

cleaned_df.to_csv("students_cleaned.csv", index=False)
cleaned_df.to_excel("students_cleaned.xlsx", index=False)



