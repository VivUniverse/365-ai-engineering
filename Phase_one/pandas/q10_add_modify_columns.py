import pandas as pd


def modify_columns():

    """
    Time Complexity: O(n)

    This function is in charge of creating two more columns in our data frame which is a total and an average. Later the function adds 5 to every math column.
    """

    data = {
        "name":  ["Alice", "Bob", "Charlie", "Diana"],
        "math":  [85, 92, 78, 95],
        "english": [90, 88, 82, 79]
    }

    df = pd.DataFrame(data)

    df["total"] = df["math"] + df["english"]
    df["average"] = df["total"] / 2
    df["math"] += 5

    print(df)

modify_columns()
