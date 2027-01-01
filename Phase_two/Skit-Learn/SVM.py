from sklearn.svm import SVC

X = [[9], [12], [18], [21], [25], [30], [40], [27], [90]]
Y = ["fail", "fail", "fail", "fail", "pass", "pass", "pass", "fail", "pass"]

model = SVC(kernel='linear', C=0.001)
model.fit(X, Y)

prediction_one = model.predict([[24]])
prediction_two = model.predict([[25]])

print(model.support_vectors_)
print(prediction_one)
print()
print(prediction_two)

print()
print()

model = SVC(kernel='linear', C=1000)
model.fit(X, Y)

prediction_one = model.predict([[26]])
prediction_two = model.predict([[27]])

print(model.support_vectors_)
print(prediction_one)
print()
print(prediction_two)



