def contains_duplicate(items):

    """
    Time Complexity: O(n)

    This function is in charge of iterating over a list and if an item is in a set called seen the function returns true else it adds that item to seen and if no duplicates were found then the function returns false
    """


    seen = set()

    for item in items:
        if item in seen:
            return True
        else:
            seen.add(item)

    return False


print(contains_duplicate([1, 2, 3, 4, 5]))
print(contains_duplicate([1, 2, 3, 2, 5]))
