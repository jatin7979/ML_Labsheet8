# Task 3
# Use AgglomerativeClustering from Scikit-learn to label clusters and visualize
# ----------------------


def task_3():
X, _ = make_blobs(n_samples=300, n_features=6, centers=4, random_state=0)
Xs = StandardScaler().fit_transform(X)
agg = AgglomerativeClustering(n_clusters=4, linkage='ward')
labels = agg.fit_predict(Xs)


# visualize using PCA to 2D
pca = PCA(n_components=2).fit_transform(Xs)
_plot_scatter(pca, labels, title='Agglomerative labels (PCA 2D)')
print('Cluster counts:', np.bincount(labels))