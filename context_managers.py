class ManagedFile:
    def __init__(self, filename, mode):
        self.filename = filename
        self.mode = mode

    def __enter__(self):
        self.file = open(self.filename, self.mode)
        return self.file       # hand the file to the "as" variable

    def __exit__(self, exc_type, exc_value, traceback):
        self.file.close()      # ALWAYS closes — no matter what
        return False
    


# Write to file
with ManagedFile("test.txt", "w") as f:
    f.write("hello\n")
    f.write("world\n")

# Read from file
with ManagedFile("test.txt", "r") as f:
    print(f.read())    # → "hello\nworld\n"