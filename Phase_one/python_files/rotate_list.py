def rotate_list(items: list, k: int) -> list:

    """
    Time Complexity: O(n)

    This function moves the last items (k) to the front

    """

    k = k % len(items)

    result = items[-k:] + items[:-k]

    return result


print(rotate_list([1, 2, 3, 4, 5], 2))
print(rotate_list([1, 2, 3, 4, 5], 7))
