def two_sum(numbers: list, target: int) -> list:

    """
    Time Complexity: O(n)
    Uses a for loop to iterate over a list.
    This function iterates over a list of numbers and returns the index of two numbers with adds up to a target parameter.
    """

    seen = {}
    for index, num in enumerate(numbers):
        compliment = target - num

        if compliment in seen:
            return [seen[compliment], index]

        else:
            seen[num] = index

numbers = [2, 7, 11, 15]
target = 9
print(two_sum(numbers, target))
