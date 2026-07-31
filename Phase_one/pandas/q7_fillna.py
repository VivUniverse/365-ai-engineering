import pandas as pd


def missing_values():

    """
    Time Complexity: O(n)

    This function is in charge of replacing missing values with either 0 or "unknown" based on what the column is.
    """


    data = {
        "name":   ["Alice", "Bob", "Charlie", "Diana"],
        "age":    [25, None, 30, None],
        "score":  [88, 92, None, 79],
        "city":   ["Austin", "Dallas", None, "Houston"]
    }

    df = pd.DataFrame(data)
    df["age"] = df["age"].fillna(0)
    df["score"] = df["score"].fillna(0)
    df["city"] = df["city"].fillna("unknown")

    print(df)

missing_values()
