class Queue:
    def __init__(self):
        """ Create Constructor"""
        self.items = []

    def enqueue(self, item):
        """ This uses big o notation O(1) - No looping; adds item to the queue """
        self.items.append(item)

    def dequeue(self):
        """ This uses big o notation O(n) - Python loops internally; removes and returns the last item form the queue """
        if self.is_empty():
            return None
        else:
            return self.items.pop(0)

    def peek(self):
        """ This uses big o notation O(1) - No looping; peeks the last item of the queue and returns it without removing it """
        if self.is_empty():
            return None
        else:
            return self.items[0]

    def is_empty(self):
        """ This uses big o notation O(1) - No looping; checks if queue is empty """
        return len(self.items) == 0

    def size(self):
        """ This uses big o notation O(1) - No looping; returns the size of the queue """
        return len(self.items)



if __name__ == '__main__':
    Queue()

