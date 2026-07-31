def count_frequencies(items: list) -> dict:

    """
    Time Complexity: O(n)
    We loop through the list once. For each item we either
    increment its count or add it as a new key. Both operations
    are O(1), so the total is O(n).
    """
    items_dict = {}
    for item in items:
        if item in items_dict:
            items_dict[item] += 1

        else:
            items_dict[item] = 1

    return items_dict


items = ["apple", "banana", "apple", "cherry", "banana", "apple"]
print(count_frequencies(items))
