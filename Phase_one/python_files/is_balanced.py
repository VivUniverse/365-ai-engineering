from stack import Stack


def reverse_words(sentence):

    """
    Reverses the order of words in a sentence using a Stack.

    Time Complexity: O(n) — we loop through every word twice: once to push
    onto the stack, once to pop off. Every push and pop is O(1), so the
    loops drive the complexity.
    """


    list_of_words = sentence.split()
    reversed_words = []
    s = Stack()

    for word in list_of_words:
        s.push(word)

    while not s.is_empty():
        reversed_words.append(s.pop())

    return " ".join(reversed_words)


print(reverse_words("I love Python"))
print(reverse_words("world hello"))
print(reverse_words("one"))
print(reverse_words("the cat sat on a mat"))
