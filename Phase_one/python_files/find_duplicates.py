def find_duplicates(items):


    """
    Time Complexity: O(n)
    This function is in charge of iterating over a list of items and tell us which items in the list were repeated more than once.
    """


    freq = {}
    result = []
    for item in items:
        if item in freq:
            freq[item] += 1
        else:
            freq[item] = 1

    for key, value in freq.items():
        if value > 1:
            result.append(key)

    return result

items = ["cat", "dog", "cat", "rat", "dog", "cat"]
print(find_duplicates(items))
