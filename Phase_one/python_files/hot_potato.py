from queue import Queue

def hot_potato(names: list, nums: int) -> str:

    """
    Simulates a hot potato game. Names are loaded into a queue and the potato
    is passed nums times around the circle. Whoever holds it after nums passes
    is eliminated. Last name remaining wins.

    Big O: O(n * k) — for every name eliminated (n times),
    we do k passes around the queue. Two nested loops multiplied.
    """

    q = Queue()

    for name in names:
        q.enqueue(name)

    while q.size() > 1:
        for _ in range(nums):
            front = q.dequeue()
            q.enqueue(front)

        q.dequeue()


    return q.peek()


print(hot_potato(["Alice", "Charlie", "Bob", "Alex", "Sarah", "Nova", "Danna", "Hanna"], 3))


