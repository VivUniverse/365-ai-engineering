from sklearn.cluster import DBSCAN

X = [[1], [2], [3], [4], [5], [20], [50], [51], [52], [53]]

model = DBSCAN(eps=3, min_samples=3)
model.fit(X)

print(model.labels_)
