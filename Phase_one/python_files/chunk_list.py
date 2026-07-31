def chunk_list(items: list, size: int) -> list:

    """
    Time Complexity: O(n)

    This function iterates over a list and splits it into smaller chunks
    """

    result = []

    for i in range(0, len(items), size):
        result.append(items[i: i+size])

    return result

print(chunk_list([1,2,3,4,5,6,7], 3))
print(chunk_list([1,2,3,4,5], 2))
