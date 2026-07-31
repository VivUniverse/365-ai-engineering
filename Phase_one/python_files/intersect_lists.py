def intersect_lists(list_a: list, list_b: list) -> list:

    """
    Time Complexity: O(n)

    This function is in charge of iterating over a list and if an item from list a is in list b we append that item to result.
    """

    set_b = set(list_b)
    result = []

    for item in list_a:
        if item in set_b:
            result.append(item)


    return result


print(intersect_lists([1, 2, 3, 4], [2, 3, 5]))
print(intersect_lists([10, 20, 30], [10, 30, 40]))
