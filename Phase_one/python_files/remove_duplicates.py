def remove_duplicates(items: list) -> list:

    """
    Time Complexity: O(n)

    This function iterates over a list of items and if the item is not currently in a set of seen then we append that item to our list of results (helps avoid duplicates in a list) and add that item to out set.
    """

    result = []
    seen = set()

    for item in items:
        if item not in seen:
            result.append(item)
            seen.add(item)

    return result

print(remove_duplicates([1, 2, 3, 1, 2, 4]))
print(remove_duplicates([5, 3, 3, 1, 5]))


