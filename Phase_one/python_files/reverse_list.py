def reverse_list(items: list) -> list:

    """
    Time Complexity: O(n)

    This function is in charge of iterating over a list of items and returning it in reverse order
    """


    result = []

    for item in range(len(items) - 1, -1, -1):
        result.append(items[item])

    return result

print(reverse_list([1, 2, 3, 4, 5, 6, 7, 8, 9]))
print(reverse_list([3, 4, 56, 7, 4, 3, 4, 6, 10]))
