# Classical Machine Learning (Scikit-Learn) — Full Summary

**Phase 2 — Math & ML Foundations**
Covers: Regression, Classification, Clustering, and Dimensionality Reduction (PCA)
All topics below: taught, hand-verified against real code, and closed.

---

## 1. Regression

### Linear Regression
- Supervised — has `X` (input) and `y` (answer key/label) for every row.
- `X[i]` and `y[i]` are a matched pair describing the SAME real case, not two separate histories.
- Core loop: model makes a guess → measures error → adjusts using **gradient descent** (directed, logical steps guided by the slope at each point — NOT random trial and error).
- Syntax:
  ```python
  from sklearn.linear_model import LinearRegression
  model = LinearRegression()
  model.fit(X, y)
  model.coef_        # the learned weight(s)
  model.intercept_   # the learned intercept
  model.predict(X_new)
  ```
- Prediction formula: `prediction = weight × input + intercept`

### Logistic Regression
- Probability-first framing, not a straight-line predictor.
- `predict_proba()` gives the actual probability; a hard **50% decision boundary** determines the final class — no rounding involved, it's a strict cutoff.
- Small input changes near the boundary can flip the predicted class (e.g. 4.5 → 4.51 flipping Fail → Pass).

### Ridge Regression
- **Problem it solves:** plain gradient descent has no built-in brakes — it will exploit ANY pattern in training data, even a coincidental one, producing huge/extreme weights that overfit and fail to generalize to new data.
- **Weight** = the universal ML term for a coefficient (same concept as `.coef_`, just the general cross-model name).
- Huge weight = model claiming an extreme, overconfident relationship — usually a training-data coincidence, not a real stable pattern.
- **Ridge loss function:**
  ```
  Loss = Error + alpha × Sum(weight²)
  ```
  - `alpha = 0` → collapses to plain Linear Regression (no penalty at all).
  - `alpha` large → squeezes weights toward 0; model retreats toward "predict the average" as the safest fallback.
  - `alpha` is an **unbounded hyperparameter** — not a 0–1 slider.
- Syntax:
  ```python
  from sklearn.linear_model import Ridge
  model = Ridge(alpha=...)
  model.fit(X, y)
  ```

---

## 2. Classification

### Decision Trees
- Splits data using **information gain** to pick the root node and each subsequent branch.
- `.fit()` does NOT universally mean "gradient descent" — `.fit()` means "train using whatever process THIS model needs." The engine differs per model type.
- Syntax:
  ```python
  from sklearn.tree import DecisionTreeClassifier
  model = DecisionTreeClassifier()
  model.fit(X, y)
  model.predict(X_new)
  ```
  ```python
  from sklearn.tree import export_text
  print(export_text(model))   # visualize the tree
  ```

### Random Forests
- **Problem it solves:** a single tree isn't trustworthy alone — it can fit training data perfectly (high variance) while failing on new data.
- **Trick #1 — Bootstrapping:** each tree trains on a random sample of rows, drawn **with replacement**, so every sample stays full-sized but different from the others (unlike non-overlapping splits, which starve each tree of data, or simple reordering, which gives zero diversity).
- **Trick #2 — Random feature subsets:** each split only considers a random subset of features, forcing trees to sometimes use the best AVAILABLE feature rather than the globally best one — this is why it's called "Random Forest," not just "Bootstrapped Forest" (two separate random mechanisms combined).
- Averaging many diverse trees cancels out individual random noise/mistakes.
- `random_state` = a seed for reproducibility (locks the sequence of random choices so reruns match) — does NOT mean all trees see the same data, and is unrelated to row count.
- Syntax:
  ```python
  from sklearn.ensemble import RandomForestClassifier
  model = RandomForestClassifier(n_estimators=100, max_features='sqrt', random_state=42)
  model.fit(X, y)
  model.predict([[val1, val2]])   # note: 2D input shape required
  ```

### SVMs (Support Vector Machines)
- Only the closest points from each group — the **support vectors** — determine the decision boundary/cutoff. Points far from the boundary have zero effect on it.
- `support_vectors_` = the raw closest data points themselves, NOT the calculated midpoint/boundary value (the boundary is calculated FROM them, e.g. `(21+25)/2 = 23`).
- `kernel='linear'` = straight-line boundary only. Non-linear kernels (`rbf`, `poly`) exist but are a later/deferred topic.
- **`C` hyperparameter — the error-penalty knob:**
  - High `C` = strict, low tolerance for misclassification, boundary contorts to fit outliers (the actually "flexible"/overfitting-prone direction).
  - Low `C` = forgiving, high tolerance, stable boundary.
  - **Opposite risk direction from Ridge's `alpha`:** high alpha = safer/more caution; high C = riskier/less caution.
  - `C` doesn't blindly chase every misclassification — it weighs the COST of one nearby violation against the cost of dragging the boundary far enough (causing multiple new violations) to fix a distant outlier. An outlier far from the boundary often gets left misclassified because fixing it costs more than it's worth.
- Syntax:
  ```python
  from sklearn.svm import SVC
  model = SVC(kernel='linear', C=1000)
  model.fit(X, y)
  model.support_vectors_
  model.predict([[val]])
  ```

---

## 3. Clustering

**Core distinction from everything above:** clustering is **unsupervised** — no `y`/labels at all, only raw `X`. No answer key exists to check against.

### K-Means
- With no labels, the only tool available is **distance/gap size** between data points.
- `k` = the number of clusters to look for (a parameter you choose) — NOT a decision boundary/cutoff like SVMs use.
- **The k-means loop:**
  1. Pick `k`, drop `k` random centroids.
  2. Assign every point to its nearest centroid.
  3. Move each centroid to the average of its assigned points.
  4. Repeat steps 2–3 until centroids stop moving.
- **Inertia (WCSS):** sum of squared distances from every point to its own centroid. Low inertia = tight groups, high inertia = scattered groups.
  - ⚠️ Inertia mechanically keeps DROPPING as `k` increases (hits 0 when k = number of points) — lowest-inertia-wins is **not** a valid way to pick k.
- **Elbow method:** plot inertia vs. k. k-means restarts completely fresh (new random centroids, no memory of the previous k's split) at every value of k tested. The curve shows a steep drop while real structure is being found, then flattens once redundant splitting begins — the "elbow" bend point is the right k. Named for resembling a bent arm.
- Each point independently joins whichever centroid is numerically nearest to IT — never assume an even split by eyeballing; always check `.labels_` directly.
- Syntax:
  ```python
  from sklearn.cluster import KMeans
  model = KMeans(n_clusters=k)
  model.fit(X)          # no y — unsupervised
  model.cluster_centers_
  model.labels_
  model.inertia_
  ```

### DBSCAN
- Two settings only:
  - **`eps`** — a distance/radius ("how far can I look").
  - **`min_samples`** — a count ("how many neighbors needed to call it crowded").
- Three point types:
  - **Core point:** has ≥ `min_samples` neighbors within `eps` of itself.
  - **Border point:** not core itself, but within `eps` of a core point — pulled into that cluster anyway.
  - **Noise point:** neither core nor within `eps` of any core point — gets NO cluster (unlike k-means, which forces every point into a cluster).
- Core/border/noise is a pure **neighbor-count-within-eps mechanical check** — not about "willingness," social choice, motion, or time. A noise point is a single frozen-frame distance check, not about being "dynamic."
- **Chaining:** clusters form by starting at a core point, sweeping in everything within `eps`, then chaining through any of those that are ALSO core points, continuing until no more connections exist. The next unvisited point starts a new cluster. Specific cluster ID numbers (0, 1, 2...) are arbitrary order-of-discovery — the grouping itself is the meaningful signal, not the digit.
- No `.cluster_centers_` exists for DBSCAN — clusters form via chaining connected core points, not a centroid average.
- `.labels_` can contain `-1` for noise — a fixed sklearn convention, not a real cluster ID.
- Syntax:
  ```python
  from sklearn.cluster import DBSCAN
  model = DBSCAN(eps=..., min_samples=...)
  model.fit(X)     # same unsupervised pattern as KMeans
  model.labels_
  ```

---

## 4. Dimensionality Reduction — PCA

- **Problem it solves:** datasets often have redundant columns (e.g. rooms & bedrooms, height & weight) that repeat signal without adding real unique information — this bloats the model and creates more room for overfitting to noise.
- PCA does NOT just delete columns. It builds **brand new columns** ("principal components"), each a calculated mathematical BLEND of the original columns — engineered to capture maximum spread (how different rows are from each other).
- **Order matters and is forced:**
  - **PC1** = the one new column capturing the MOST possible spread from the original data.
  - **PC2** = captures whatever spread is LEFT OVER after PC1 already took its share — PC2's job is defined in terms of PC1's leftovers, so it cannot be calculated before PC1 exists.
- High redundancy between original columns (e.g. height & weight moving together) means PC1 alone can preserve almost all the distinguishing information between rows — a single blended number can still tell every row apart in the same relative order as the original columns did.
- PCA centers data around zero before blending — negative/positive signs on the output indicate which side of the group average a row falls on, not "bad" vs. "good."
- The output values are NEW numbers, not a copy of any original column — don't expect to see original values reappear.
- Syntax:
  ```python
  from sklearn.decomposition import PCA
  pca = PCA(n_components=2)      # how many components to keep
  X_reduced = pca.fit_transform(X)   # no y — unsupervised, combines fit() + transform()
  ```

---

## Status

✅ Regression (Linear, Logistic, Ridge) — COMPLETE
✅ Classification (Decision Trees, Random Forests, SVMs) — COMPLETE
✅ Clustering (K-Means, DBSCAN) — COMPLETE
✅ Dimensionality Reduction (PCA) — COMPLETE

**Classical ML (Scikit-Learn) is now fully complete.**

**Next up:** Model Evaluation — train/test splits, cross-validation, confusion matrices, precision/recall/F1, ROC curves and AUC, overfitting/underfitting and regularization — leading into **Project 2**.
