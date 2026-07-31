def flatten_list(items: list) -> list:

    """
    Time Complexity: O(n)

    This function iterates over a list of integers using a for loop and if the function finds a nested list then it uses another for loop to iterate over that list (nested loop)
    """

    result = []

    for item in items:
        if isinstance(item, list):
            for i in item:
                result.append(i)

        else:
            result.append(item)

    return result

print(flatten_list([1, [2, 3], [4, 5], 6]))
print(flatten_list([[10, 20], 30]))
