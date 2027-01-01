from sklearn.ensemble import RandomForestClassifier

# 1 = Sunny, 0 = Rainy
X = [
    [1, 75],
    [0, 60],
    [1, 50],
    [0, 40],
    [1, 80]
]

Y = [1, 0, 0, 0, 1]

model = RandomForestClassifier(n_estimators=100, max_features='sqrt', random_state=42)

model.fit(X, Y)
prediction = model.predict([[1, 88]])

print(prediction)
