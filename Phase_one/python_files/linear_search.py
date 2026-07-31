class Stack:
    def __init__(self):
        # O(1) - just creating an empty list, no looping
        self.items = []

    def push(self, item):
        # O(1) - append always adds to the end, instant
        self.items.append(item)

    def pop(self):
        # O(1) - removing from the end, no shifting needed
        if self.is_empty():
            return "Stack is empty"
        return self.items.pop()

    def peek(self):
        # O(1) - Does not iterate over anyting
        if self.is_empty():
            return "Stack is empty"
        else:
            return self.items[-1]


    def is_empty(self):
        # O(1) - Does not iterate over anything
        return len(self.items) == 0

    def size(self):
        # O(1) - Returns the size of my list (no looping)
        return len(self.items)

s = Stack()
s.push(10)
s.push(20)
s.push(30)
print(s.peek())
print(s.pop())
print(s.pop())
print(s.size())
print(s.is_empty())
print(s.pop())
print(s.is_empty())
print(s.pop())
