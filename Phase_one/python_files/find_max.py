def find_max(numbers: list) -> int:

    """
    Time Complexity: O(n)

    This function iterates over a list and returns the biggest number in the list.
    """
    best = numbers[0]

    for num in numbers:
        if num > best:
            best = num

    return best

print(find_max([-2, 3, 6, 12, 17, 5]))
print(find_max([1, -3, -7, 0, 4, 9]))

