from sklearn.linear_model import LinearRegression

sqrt = [[1000], [1500], [2000], [2500], [3000]]
prices = [200000, 250000, 300000, 350000, 400000]

model = LinearRegression()
model.fit(sqrt, prices)
prediction = model.predict([[1000]])

print(f"Prediction: {prediction}")
print(f"Slope (m): {model.coef_}")
print(f"Intercept (b): {model.intercept_}")
