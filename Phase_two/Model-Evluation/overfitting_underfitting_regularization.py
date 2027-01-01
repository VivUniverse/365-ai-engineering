import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

X = np.linspace(0, 10, 100)
y_true = 3 * X + 5

noise = np.random.normal(0, 2, size=100)
y = y_true + noise
X = X.reshape(-1, 1)

X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.2)

model_low = Ridge(alpha=0.01)
model_low.fit(X_train, Y_train)

model_moderate = Ridge(alpha=1)
model_moderate.fit(X_train, Y_train)

model_high = Ridge(alpha=10000)
model_high.fit(X_train, Y_train)

print(model_low.score(X_train, Y_train))
print(model_low.score(X_test, Y_test))
print()
print(model_moderate.score(X_train, Y_train))
print(model_moderate.score(X_test, Y_test))
print()
print(model_high.score(X_train, Y_train))
print(model_high.score(X_test, Y_test))
