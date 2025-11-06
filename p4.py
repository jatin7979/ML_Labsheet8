# Task 4
# Apply hierarchical clustering on customer segmentation data
# ----------------------


def task_4():
# synthetic customer data: features could be [age, income, spend_score, visits, tenure, recency]
X, y = make_blobs(n_samples=500, n_features=6, centers=5, cluster_std=1.5, random_state=42)
Xs = StandardScaler().fit_transform(X)


Z = linkage(Xs, method='ward')
_plot_dendrogram(Z, truncate_mode='lastp', p=30, title='Customer segmentation dendrogram (truncated)')


clusters = fcluster(Z, 5, criterion='maxclust')
print('Cluster counts (customer):', np.bincount(clusters)[1:])


# Visualize clusters via PCA
pca2 = PCA(n_components=2).fit_transform(Xs)
_plot_scatter(pca2, clusters, title='Customer clusters (PCA 2D)')