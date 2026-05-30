def auth_check(func):
    def wrapper(is_logged_in):
        if is_logged_in:
            func()
        else:
            print("⛔ Access Denied. Please log in.")
    return wrapper

@auth_check
def view_dashboard():
    print("🎉 Welcome to your Dashboard!")

view_dashboard(is_logged_in=True)
view_dashboard(is_logged_in=False)
