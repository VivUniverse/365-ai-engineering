from sklearn.metrics import precision_score, recall_score, f1_score

y_test = ["positive", "positive", "positive", "negative", "positive", "negative", "positive", "positive", "negative", "negative"]

predictions = ["negative", "positive", "negative", "positive", "positive", "negative", "negative", "positive", "negative", "positive"]

precision = precision_score(y_test, predictions, pos_label="positive")
recall = recall_score(y_test, predictions, pos_label="positive")
f1 = f1_score(y_test, predictions, pos_label="positive")
print(precision)
print(recall)
print(f1)
