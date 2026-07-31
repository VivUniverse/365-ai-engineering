import pandas as pd

def change_data_types():

    """
    Time Complexity: O(n)

    This function changes the data types of certain columns to a custom data type using the .astype() method.
    """


    data = {
        "name":  ["Alice", "Bob", "Charlie", "Diana"],
        "age":   [25.0, 30.0, 35.0, 28.0],
        "score": [88.0, 92.0, 79.0, 85.0],
        "pass":  [1, 0, 1, 1]
    }

    df = pd.DataFrame(data)

    print(df.dtypes)

    df["age"] = df["age"].astype(int)
    df["score"] = df["score"].astype(int)
    df["pass"] = df["pass"].astype(bool)

    print()
    print(df.dtypes)
    print()
    print(df)

change_data_types()
