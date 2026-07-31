import pandas as pd

def filtering_data():

    """
    Time Complexity: O(1)

    This function is in charge of filtering a dictionary and display output based on what the filter requirements are.
    """

    stat_dict: list = [
        {"name": "Alice", "age": 23, "score": 90},
        {"name": "Bob", "age": 53, "score": 53},
        {"name": "Charlie", "age": 32, "score": 69},
        {"name": "Hanna", "age": 18, "score": 93},
        {"name": "Nova", "age": 28, "score": 89}
    ]


    df = pd.DataFrame(stat_dict)

    print(df)
    print(f"\nHere are the scores above the grade of 70:\n")
    print(df[df["score"] > 70])
    print(f"\nHere are the ages below the age or equal to the age of 30:\n")
    print(df[df["age"] <= 30])


filtering_data()
