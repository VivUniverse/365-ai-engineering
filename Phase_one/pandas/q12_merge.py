import pandas as pd


def merge_data():

    """
    Time Complexity: O(n + m)

    This function merges two data frames.
    """


    employees = {
        "name": ["Alice", "Bob", "Charlie", "Diana", "Eve"],
        "dept_id": [1, 2, 2, 3, 1]
    }

    departments = {
        "dept_id": [1, 2, 3],
        "dept_name": ["HR", "Engineering", "Marketing"]
    }

    df_employees = pd.DataFrame(employees)
    df_departments = pd.DataFrame(departments)

    merged_df = pd.merge(df_employees, df_departments, on="dept_id")

    print(merged_df)

merge_data()
