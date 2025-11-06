# Task 18
# Apply clustering on PCA-reduced data and original data, compare Silhouette Scores
# ----------------------


def task_18():
scaler = StandardScaler().fit(X_wine)
Xs = scaler.transform(X_wine)


k_orig = KMeans(n_clusters=3, random_state=42).fit(Xs)
sil_orig = silhouette_score(Xs, k_orig.labels_)


Xp2 = PCA(n_components=2).fit_transform(Xs)
k_p2 = KMeans(n_clusters=3, random_state=42).fit(Xp2)
sil_p2 = silhouette_score(Xp2, k_p2.labels_)


print('Silhouette original:', sil_orig)
print('Silhouette PCA(2):', sil_p2)