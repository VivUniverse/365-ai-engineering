from sklearn.tree import DecisionTreeClassifier, export_text

# 1 = Sunny, 0 = Rainy
X = [
    [1, 75],
    [0, 60],
    [1, 50],
    [0, 40],
    [1, 80]
]

Y = [1, 0, 0, 0, 1]

model = DecisionTreeClassifier()
model.fit(X, Y)

print(export_text(model, feature_names=["weather", "temp"]))
print(model.predict([[1, 90]]))
