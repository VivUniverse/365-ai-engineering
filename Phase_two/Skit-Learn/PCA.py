from sklearn.decomposition import PCA

X = [
    [60, 120],
    [62, 130],
    [70, 180],
    [72, 190]
]

pca = PCA(n_components=1)
X_reduced = pca.fit_transform(X)
print(X_reduced)
