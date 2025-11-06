# Task 8
# Plot explained variance ratio using a scree plot
# ----------------------


def task_8():
Xs = StandardScaler().fit_transform(X_wine)
pca = PCA().fit(Xs)
evr = pca.explained_variance_ratio_
plt.figure(figsize=(6,4))
plt.plot(np.arange(1, len(evr)+1), evr, marker='o')
plt.title('Scree plot (explained variance ratio)')
plt.xlabel('Principal component')
plt.ylabel('Explained variance ratio')
plt.tight_layout()
plt.show()