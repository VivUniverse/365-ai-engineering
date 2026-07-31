def word_count(sentence):

    """
    Time Complexity: O(n)
    This function is in charge of converting a string to a list using the .split method and lower casing it using the .lower method and then iterating over the list and returning a dict with has the items of the list as its key and how many times did a word occur as its value.
    """

    word_dict = {}
    list_of_words = sentence.lower().split(" ")

    for char in list_of_words:
        if char in word_dict:
            word_dict[char] += 1

        else:
            word_dict[char] = 1

    return word_dict


print(word_count("the cat sat on the mat"))
