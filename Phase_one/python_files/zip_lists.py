def zip_lists(list_a, list_b) -> list:

    """
    Time Complexity: O(n)

    This function is in charge of iterating over two lists at the same exact time using a for loop and appending them to a result's list.
    """

    result = []

    for i in range(len(list_a)):
        result.append((list_a[i], list_b[i]))

    return result

print(zip_lists([1, 2, 3], [4, 5, 6]))
print(zip_lists([10, 20], [30, 40]))
