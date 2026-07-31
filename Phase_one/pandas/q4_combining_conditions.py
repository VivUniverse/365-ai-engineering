import pandas as pd


def combining_conditions():

    """
    Time Complexity: O(n)

    This function is in charge of filtering series and combining conditions.
    """


    stat_dict: list = [
        {"name": "Alice", "age": 23, "score": 90},
        {"name": "Bob", "age": 53, "score": 93},
        {"name": "Charlie", "age": 32, "score": 69},
        {"name": "Hanna", "age": 18, "score": 93},
        {"name": "Nova", "age": 28, "score": 89},
        {"name": "Steve", "age": 21, "score": 78}
    ]

    df = pd.DataFrame(stat_dict)

    print("This is the entire data frame:\n")
    print(df)
    print(f"\nHere are scores greater than 70 and ages less than 30:\n")
    print(df[(df["score"] > 70) & (df["age"] < 30)])
    print(f"\nHere are either scores that are greater than 70 or ages that are less than 30:\n")
    print(df[(df["score"] > 70 ) | (df["age"] < 30)])


combining_conditions()
