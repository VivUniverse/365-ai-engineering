import numpy as np
from sklearn.linear_model import Ridge

X = np.array([[1], [2], [3], [4], [5], [6], [7], [8]])
Y = np.array([52, 55, 61, 64, 70, 75, 78, 85])

model = Ridge(alpha=50000)
model.fit(X, Y)

prediction = model.predict([[12]])
print(model.coef_)
print(model.intercept_)
print(prediction)
