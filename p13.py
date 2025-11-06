# Task 13
# Visualize how data distribution changes before and after PCA
# ----------------------


def task_13():
scaler = StandardScaler().fit(X_wine)
Xs = scaler.transform(X_wine)
# plot first two original scaled features
plt.figure(figsize=(6,5))
plt.scatter(Xs[:,0], Xs[:,1], c=y_wine)
plt.title('Original (first 2 scaled features)')
plt.xlabel(feature_names_wine[0])
plt.ylabel(feature_names_wine[1])
plt.tight_layout()
plt.show()


# plot first two PCA components
Xp = PCA(n_components=2).fit_transform(Xs)
_plot_scatter(Xp, y_wine, title='After PCA (2 PCs)')