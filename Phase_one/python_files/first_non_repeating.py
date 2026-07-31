def first_non_repeating(s):

    """ Time Complexity: O(n)
    This function iterates over a string given by the user using a for loop and returns the first non repeating character.
    """


    freq = {}

    for char in s:
        if char in freq:
            freq[char] += 1
        else:
            freq[char] = 1

    for char in s:
        if freq[char] == 1:
            return char

    return None



print(first_non_repeating("aabbcde"))
print(first_non_repeating("aabb"))
