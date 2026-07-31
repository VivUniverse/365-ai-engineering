def most_frequency(items: list) -> str:

    """
    Time Comlexity: O(n)
    This function iterates over a list of items of items provided by the user; it retuns the key (the item that has occured the most in the list).
    """

    freq = {}
    best_item = None
    best_count = 0
    for item in items:
        if item in freq:
            freq[item] += 1
        else:
            freq[item] = 1


    for key, value in freq.items():
        if value > best_count:
            best_count = value
            best_item = key

    return best_item

items = ["cat", "dog", "cat", "rat", "dog", "cat"]
print(most_frequency(items))
