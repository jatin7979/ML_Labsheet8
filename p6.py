# Task 6
# Load a dataset with more than 4 features and apply PCA
# ----------------------


def task_6():
print('Wine dataset shape:', X_wine.shape)
Xs = StandardScaler().fit_transform(X_wine)
pca = PCA().fit(Xs)
print('PCA components:', pca.n_components_)
print('Explained variance ratios (first 5):', pca.explained_variance_ratio_[:5])