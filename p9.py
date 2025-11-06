# Task 9
# Decide how many components to keep based on 95% cumulative explained variance
# ----------------------


def task_9():
Xs = StandardScaler().fit_transform(X_wine)
pca = PCA().fit(Xs)
cum = np.cumsum(pca.explained_variance_ratio_)
n95 = np.searchsorted(cum, 0.95) + 1
print(f'Number of components for 95% explained variance: {n95} / {len(cum)}')
plt.figure(figsize=(6,4))
plt.plot(np.arange(1, len(cum)+1), cum, marker='o')
plt.axhline(0.95, linestyle='--')
plt.title('Cumulative explained variance')
plt.xlabel('Number of components')
plt.ylabel('Cumulative explained variance')
plt.tight_layout()
plt.show()