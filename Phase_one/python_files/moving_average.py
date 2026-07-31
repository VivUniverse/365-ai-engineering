from queue import Queue

def moving_average(numbers: list, k: int) -> list:
    """
    O(n) — we iterate through every number in the list once.
    The queue acts as a fixed-size FIFO window of size k. When the window
    exceeds k, the oldest item is dequeued first before the average is calculated.

    """
    q = Queue()
    results = []
    for num in numbers:
        q.enqueue(num)

        if q.size() > k:
            q.dequeue()

        average = sum(q.items) / q.size()

        results.append(average)


    return results


print(moving_average([2, 3, 4, 5, 6, 7], 5))
