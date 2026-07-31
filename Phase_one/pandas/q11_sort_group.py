import pandas as pd


def sort_group():

    """
    Time Complexity: O(n log n)

    This function is in charge of sorting the DataFrame from highest value to lowest value which is descending order. Later this function also finds the mean value of all the department's salaries.
    """


    data = {
        "name": ["Alice", "Bob", "Charlie", "Diana", "Eve", "Frank"],
        "department": ["HR", "Engineering", "Engineering", "HR", "Marketing", "Marketing"],
        "salary": [52000, 95000, 88000, 61000, 74000, 70000]
    }

    df = pd.DataFrame(data)


    sorted_df = df.sort_values("salary", ascending=False)


    print(sorted_df)

    print()

    dept_avg = df.groupby("department")["salary"].mean()

    print(dept_avg)


sort_group()
