# Task 17
# Perform PCA followed by K-Means clustering and interpret cluster quality
# ----------------------


def task_17():
scaler = StandardScaler().fit(X_wine)
Xs = scaler.transform(X_wine)
results = []
for n in [2, 5, 10]:
Xp = PCA(n_components=n).fit_transform(Xs)
k = KMeans(n_clusters=3, random_state=42).fit(Xp)
sil = silhouette_score(Xp, k.labels_)
ari = adjusted_rand_score(y_wine, k.labels_)
results.append((n, sil, ari))
print(f'n_components={n}: Silhouette={sil:.4f}, ARI={ari:.4f}')