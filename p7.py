# Task 7
# Reduce dataset to 2 principal components and visualize using scatter plot
# ----------------------


def task_7():
Xs = StandardScaler().fit_transform(X_wine)
pca2 = PCA(n_components=2).fit_transform(Xs)
_plot_scatter(pca2, y_wine, title='Wine projected to 2 PCs (true labels)')