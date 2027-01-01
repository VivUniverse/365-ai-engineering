from sklearn.model_selection import train_test_split

X = [[9], [12], [18], [21], [25], [30], [40], [90]]
Y = ['fail', 'fail', 'fail', 'fail', 'pass', 'pass', 'pass', 'pass']

X_Train, X_Test, Y_Train, Y_Test = train_test_split(X, Y, test_size=0.2, random_state=42)

print(X_Train)
print()
print(X_Test)
print()
print(Y_Test)
print()
print(Y_Train)
