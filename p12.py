# Task 12
# Apply PCA before clustering and compare K-Means performance
# ----------------------


def task_12(n_pca=2):
scaler = StandardScaler().fit(X_wine)
Xs = scaler.transform(X_wine)


# KMeans on original scaled data
k_orig = KMeans(n_clusters=3, random_state=42).fit(Xs)
sil_orig = silhouette_score(Xs, k_orig.labels_)
ari_orig = adjusted_rand_score(y_wine, k_orig.labels_)


# KMeans on PCA-reduced data
Xp = PCA(n_components=n_pca).fit_transform(Xs)
k_pca = KMeans(n_clusters=3, random_state=42).fit(Xp)
sil_pca = silhouette_score(Xp, k_pca.labels_)
ari_pca = adjusted_rand_score(y_wine, k_pca.labels_)


print('KMeans original - Silhouette: %.4f, ARI: %.4f' % (sil_orig, ari_orig))
print('KMeans PCA(%d) - Silhouette: %.4f, ARI: %.4f' % (n_pca, sil_pca, ari_pca))