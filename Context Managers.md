Topic 3: Context Managers
What is a context manager?

    A context manager automatically sets up a resource and cleans it up the moment the with block is done — not when the whole program ends
    Works even if your code crashes inside the block

    The with statement

    with is the syntax used to ACTIVATE a context manager
    Just like @ activates a decorator

    Dunder methods

    Dunder = double underscore
    __enter__ — runs at the START of the with block, whatever it returns becomes the as variable
    __exit__ — runs at the END of the with block automatically

    __exit__ parameters full forms:

    exc_type — Exception Type -> The type of error (TypeError, FileNotFoundError, Etc...)
    exc_value — Exception Value -> Actual error MESSAGE
    traceback — Traceback -> Where exactly in the code did it crash

    __exit__ return values

    return False — show errors to the user
    return True — suppress/hide errors

    Any class with __enter__ and __exit__ works with with

    open() is just a class with these two dunder methods built in
    You can build your own!


    __init__ with context managers

    Use __init__ to pass data INTO your context manager when creating it
    __enter__ only ever takes self — never extra parameters

    pythonclass APIConnection:
        def __init__(self, api_key, endpoint):
            self.api_key = api_key
            self.endpoint = endpoint
    Naming the as variable

    Ask yourself "what AM I getting back from __enter__?"
    If returning self → name it after the object ex: connection, session
    If returning a value → name it after the value ex: IP, username

    What return self vs returning a value means

    return self → as variable becomes the whole object
    return "something" → as variable becomes that specific value
    Whatever __enter__ returns → that's what as gets

    Real world pattern
    pythonwith APIConnection("sk-abc123", "https://api.openai.com") as connection:
        print("Fetching data...")


Context Managers — time Module Notes 🗒️

    time.time()
    Returns the current time in seconds as a float. Used to capture timestamps. The difference between two time.time() calls gives you elapsed time.
    pythonstart = time.time()
    end = time.time()
    elapsed = end - start
    time.sleep(n)
    Pauses the entire program for n seconds. Used to simulate work inside a timer or add delays between operations.
    pythontime.sleep(2)  # program freezes for 2 seconds
    with without as
    You only need as when you actually need the return value of __enter__ inside the with block. If you don't need it — drop it. Cleaner code.
    pythonwith Timer():        # ✅ clean, no as needed
        time.sleep(2)

    with Timer() as t:   # ✅ only when you need t inside the block
        print(t)
    Timer Context Manager Pattern
    pythonimport time

    class Timer:
        def __enter__(self):
            print("Timer Started")
            self.start = time.time()
            return self
        
        def __exit__(self, exc_type, exc_value, traceback):
            self.elapsed = time.time() - self.start
            print(f"Elapsed: {self.elapsed:.2f} seconds")
            return False

        Exactly right!! In Python when a function returns nothing it implicitly returns None which is falsy — so it behaves exactly like return False!! Errors show!! 🧠


Drill 9 — Retry Context Manager 🗒️

    Why the loop goes OUTSIDE the with block:
    __exit__ is called ONCE per exception — it cannot re-run the with block. The loop must wrap the entire with statement so each iteration is a fresh attempt!!
    pythonattempts = 3
    while attempts > 0:
        with Retry(attempts):
            print("Attempting...")
            raise ValueError("Something went wrong!")
        attempts -= 1
    raise ValueError("Something went wrong!")
    return True in __exit__:
    Suppresses the exception so the program doesn't crash — allowing the loop to continue to the next attempt!!
    raise after the loop:
    Once all retries are exhausted the loop ends — raise forces the final exception to surface so the program doesn't fail silently!!
    Real world uses:

    Retrying failed API calls
    Reconnecting to a dropped database connection
    Retrying failed network requests

    pythonclass Retry:
        def __init__(self, number):
            self.number = number

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            if exc_type:
                print("Retrying...")
                return True