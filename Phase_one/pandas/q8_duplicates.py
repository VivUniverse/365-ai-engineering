import pandas as pd

def duplicates():

    """
    Time Complexity: O(n)

    This function goes over my DataFrame and looks for duplicates and if a duplicate is found then it prints the dupliactes and then the function consits of another print statement which prints the entire data frame without any duplicates.
    """

    data = {
        "name":  ["Alice", "Bob", "Charlie", "Bob", "Diana", "Alice"],
        "age":   [25, 30, 35, 30, 28, 25],
        "score": [88, 92, 79, 92, 85, 88]
    }

    df = pd.DataFrame(data)

    print(df[df.duplicated()])

    clean_df = df.drop_duplicates()

    print(clean_df)

duplicates()
