def find_second_largest(items: list) -> int:

    """
    Time Complexity: O(n)

    This function is in charge of iterating over a list of items and updating either the first or the second number based on what integers does the list consist of.
    """

    first_number = None
    second_number = None

    for item in items:
        if first_number is None or first_number < item:
            second_number = first_number
            first_number = item

        elif second_number is None or item > second_number:
            second_number = item

    return second_number


print(find_second_largest([3, 1, 7, 9, 4]))
print(find_second_largest([1, 2, 4, 4]))
