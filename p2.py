Task 2
# Truncate a dendrogram at a specific level to determine clusters
# ----------------------


def task_2():
Xs = StandardScaler().fit_transform(X_wine)
Z = linkage(Xs, method='ward')
_plot_dendrogram(Z, truncate_mode='lastp', p=30, title='Wine dendrogram (truncated)')


k = 3
clusters = fcluster(Z, k, criterion='maxclust')
print(f'Cluster counts when truncated to {k} clusters:', np.bincount(clusters)[1:])