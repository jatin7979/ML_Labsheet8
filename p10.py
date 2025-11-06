# Task 10
# Apply PCA on the Wine dataset and visualize the result in 2D
# ----------------------


def task_10():
Xs = StandardScaler().fit_transform(X_wine)
X2 = PCA(n_components=2).fit_transform(Xs)
_plot_scatter(X2, y_wine, title='Wine PCA (2D)')