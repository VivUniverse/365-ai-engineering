from sklearn.cluster import KMeans

X = [[100], [90], [80], [70], [60], [50]]

model = KMeans(n_clusters=2)
model.fit(X)

print(model.cluster_centers_)
print(model.labels_)
print(model.inertia_)
