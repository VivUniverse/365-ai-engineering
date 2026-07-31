class Stack:
    # Create Constructor
    def __init__(self):
        self.items = []

    # This does require a big o notation
    # This uses O(1) - no looping going on here; just appending
    def push(self, item):
        self.items.append(item)

    # This does require a big o notation
    # This uses O(1) - no looping; just poping and checking if stack is empty
    def pop(self):
        if self.is_empty():
            return None
        else:
            return self.items.pop()

    # This does require a big o notation
    # This uses O(1) - no looping; just returns the top item and check if stack is empty
    def peek(self):
        if self.is_empty():
            return None
        else:
            return self.items[-1]

    # This does require a big o notation
    # This uses O(1) - no looping; true if stack is empty else false
    def is_empty(self):
        return len(self.items) == 0

    # This does require a big o notation
    # This uses O(1) - no looping; just returns the len of stack
    def size(self):
        return len(self.items)






# This uses big O notation - O(n)
def reverse_string(text):
    s = Stack()
    reversed_string = ""

    for char in text:
        s.push(char)

    while s.items:
        reversed_string += s.pop()

    return reversed_string



print(reverse_string("hello"))
print(reverse_string("abcde"))
print(reverse_string("a"))
print(reverse_string(""))
