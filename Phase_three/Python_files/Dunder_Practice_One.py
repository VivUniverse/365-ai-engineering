class Gradebook:
    # Constructor
    def __init__(self):
        # Create an Instance Atributes
        self.scores = [60, 81, 99, 74]

    # Define len's dunder method?
    def __len__(self):
        return len(self.scores)

    # Define getitem's dunder method?
    def __getitem__(self, i):
        return self.scores[i]

# Create an object
book = Gradebook()

# Display the values
print(len(book))
print(book[1])
print(book[3])
