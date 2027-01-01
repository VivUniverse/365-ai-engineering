import numpy as np

houses = np.array([
    [3, 2, 1500],
    [4, 3, 2200],
    [2, 1, 900]
]
)
weights = np.array([10000, 5000, 100])

prediction = np.dot(houses, weights)
print(prediction)
