from sklearn.linear_model import LogisticRegression

hours = [[1], [2], [3], [4], [5], [6], [7], [8]]
results = [0, 0, 0, 0, 1, 1, 1, 1] # 0 = Fail and 1 = Pass

model = LogisticRegression()
model.fit(hours, results)

prediction = model.predict_proba([[4.51]])

print(f"Prediction for 4.5 hours studied: {prediction}")
