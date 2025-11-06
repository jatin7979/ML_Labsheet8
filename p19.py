# Task 19
# Implement end-to-end unsupervised learning pipeline: Load → Preprocess → PCA → Cluster → Evaluate
# ----------------------


def task_19():
from sklearn.pipeline import Pipeline
pipe = Pipeline([
('scaler', StandardScaler()),
('pca', PCA(n_components=2)),
('kmeans', KMeans(n_clusters=3, random_state=42))
])
pipe.fit(X_wine)
Xp = pipe.named_steps['pca'].transform(pipe.named_steps['scaler'].transform(X_wine))
labels = pipe.named_steps['kmeans'].labels_
sil = silhouette_score(Xp, labels)
ari = adjusted_rand_score(y_wine, labels)
print('Pipeline results: Silhouette=%.4f, ARI=%.4f' % (sil, ari))
_plot_scatter(Xp, labels, title='Pipeline: PCA(2) -> KMeans')