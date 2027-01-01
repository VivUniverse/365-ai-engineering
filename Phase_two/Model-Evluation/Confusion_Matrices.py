from sklearn.metrics import accuracy_score

y_test      = ["pass", "fail", "pass", "pass", "fail", "pass"]
predictions = ["pass", "fail", "fail", "pass", "fail", "fail"]

accuracy = accuracy_score(y_test, predictions)
print(accuracy)
