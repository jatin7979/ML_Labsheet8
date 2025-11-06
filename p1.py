# Common imports used by multiple tasks
plt.show()


# Load Wine dataset (used by many tasks)
_wine = datasets.load_wine()
X_wine = _wine.data
y_wine = _wine.target
feature_names_wine = _wine.feature_names


# Small text corpus for TF-IDF demo
_corpus = [
"I love apples and bananas",
"Bananas are great and apples are tasty",
"I dislike rainy days",
"Rainy weather makes me sad",
"This product is great and useful",
"I found the product useless and bad",
"Happy days and happy life",
"Sad moments make us grow"
] * 10


# ----------------------
# Task 1
# Hierarchical clustering on scaled vs unscaled data and compare clusters
# ----------------------


def task_1():
X, y = make_blobs(n_samples=400, n_features=6, centers=4, cluster_std=1.1, random_state=42)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


Z_unscaled = linkage(X, method='ward')
Z_scaled = linkage(X_scaled, method='ward')


print('\nDendrogram (unscaled)')
_plot_dendrogram(Z_unscaled, truncate_mode='lastp', p=30, title='Dendrogram (Unscaled - truncated)')
print('\nDendrogram (scaled)')
_plot_dendrogram(Z_scaled, truncate_mode='lastp', p=30, title='Dendrogram (Scaled - truncated)')


clusters_unscaled = fcluster(Z_unscaled, 4, criterion='maxclust')
clusters_scaled = fcluster(Z_scaled, 4, criterion='maxclust')


ari_u = adjusted_rand_score(y, clusters_unscaled)
ari_s = adjusted_rand_score(y, clusters_scaled)


print(f'Adjusted Rand Index (unscaled vs true): {ari_u:.4f}')
print(f'Adjusted Rand Index (scaled vs true): {ari_s:.4f}')