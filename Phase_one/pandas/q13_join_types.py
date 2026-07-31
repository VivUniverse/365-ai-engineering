import pandas as pd

def join_types():

    """
    Time Complexity: O(n + m)

    This function is in charge of merging two dataframes from the left side which means all rows from the left data frames survives.
    """
    employees = {
        "name": ["Alice", "Bob", "Charlie"],
        "dept_id": [1, 2, 99]
    }

    departments = {
        "dept_id": [1, 2, 3],
        "dept_name": ["HR", "Engineering", "Marketing"]
    }

    df_employees = pd.DataFrame(employees)
    df_departments = pd.DataFrame(departments)


    merged_df = pd.merge(df_employees, df_departments, on="dept_id", how="left")

    print(merged_df)


join_types()
