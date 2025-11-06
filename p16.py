# Task 16
# Compare K-Means vs Hierarchical clustering on the same dataset and visualize
# ----------------------


def task_16():
scaler = StandardScaler().fit(X_wine)
Xs = scaler.transform(X_wine)
X2 = PCA(n_components=2).fit_transform(Xs)


# KMeans
k = KMeans(n_clusters=3, random_state=42).fit(X2)
sil_k = silhouette_score(X2, k.labels_)


# Agglomerative
ag = AgglomerativeClustering(n_clusters=3).fit(X2)
sil_ag = silhouette_score(X2, ag.labels_)


print('Silhouette KMeans (2PC): %.4f' % sil_k)
print('Silhouette Agglomerative (2PC): %.4f' % sil_ag)


_plot_scatter(X2, k.labels_, title='KMeans (Wine PCA2)')
_plot_scatter(X2, ag.labels_, title='Agglomerative (Wine PCA2)')