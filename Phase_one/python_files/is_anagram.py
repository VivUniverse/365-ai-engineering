def is_anagram(s, t):

    """
    Time Complexity: O(n)

    This function is in charge of iterating over two strings and comparing if the strings are anagrams; if they are the function returns true else the function returns false.
    """

    word_dict = {}
    second_word_dict = {}

    for char in s:
        if char in word_dict:
            word_dict[char] += 1
        else:
            word_dict[char] = 1

    for char in t:
        if char in second_word_dict:
            second_word_dict[char] += 1
        else:
            second_word_dict[char] = 1

    return word_dict == second_word_dict

print(is_anagram("silent", "listen"))
print(is_anagram("world", "hello"))

