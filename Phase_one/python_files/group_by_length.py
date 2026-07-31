def group_by_length(words: list) -> dict:


    """
    Time Complexity: O(n)
    This function iterates over a list of words and stores the length of the word in a variable; if the key is not in the dict we create a new list for that word and add it to our groups' dict
    """


    groups = {}

    for word in words:
        length = len(word)
        if length not in groups:
            groups[length] = [word]

        else:
            groups[length].append(word)

    return groups


words = ["cat", "dog", "elephant", "rat", "lion", "ox"]
print(group_by_length(words))
