from queue import Queue

def print_queue(documents: tuple):

    """ This function simulates a printer where it requires a name and pages as parameters
    first in is the one that gets first out: It implemets for loops, the queue class and it's methods
    alongside print statements; It uses O(n) because we DO NOT implement nested loops """

    q = Queue()
    for doc in documents:
        q.enqueue(doc)

    while not q.is_empty():
        name, page = q.dequeue()
        print(f"Printing: {name} ({page} pages)")

    print("All documents printed.")


print_queue([("Resume", 2), ("Essay", 10), ("Photo", 1), ("Report", 15)])
