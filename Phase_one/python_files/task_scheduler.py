from queue import Queue

def task_scheduler(tasks: list, priority_bump: int) -> str:

    """
    Simulates a task scheduler using a Queue. Every priority_bump steps,
    the front task is moved to the back instead of being processed.

    Time Complexity: O(n*k) — n is the number of tasks, k is the
    priority_bump value. Each task may be bumped multiple times before
    being processed.
    """

    q = Queue()
    counter = 0

    for task in tasks:
        q.enqueue(task)

    while not q.is_empty():
        counter += 1

        if counter == priority_bump:
            dequeued = q.dequeue()
            q.enqueue(dequeued)
            counter = 0

        else:
            dequeued = q.dequeue()
            print(f"Processing: {dequeued}")


task_scheduler(["email", "backup", "sync", "report", "cleanup"], 2)
