# Task 20
# Document the impact of dimensionality reduction on clustering algorithms through visuals and metrics
# ----------------------


def task_20():
scaler = StandardScaler().fit(X_wine)
Xs = scaler.transform(X_wine)


# Original
k_orig = KMeans(n_clusters=3, random_state=42).fit(Xs)
sil_orig = silhouette_score(Xs, k_orig.labels_)
ari_orig = adjusted_rand_score(y_wine, k_orig.labels_)


# PCA-2
Xp2 = PCA(n_components=2).fit_transform(Xs)
k_p2 = KMeans(n_clusters=3, random_state=42).fit(Xp2)
sil_p2 = silhouette_score(Xp2, k_p2.labels_)
ari_p2 = adjusted_rand_score(y_wine, k_p2.labels_)


# PCA-95% components
p_all = PCA().fit(Xs)
cum = np.cumsum(p_all.explained_variance_ratio_)
n95 = np.searchsorted(cum, 0.95) + 1
Xp95 = PCA(n_components=n95).fit_transform(Xs)
k_p95 = KMeans(n_clusters=3, random_state=42).fit(Xp95)
sil_p95 = silhouette_score(Xp95, k_p95.labels_)
ari_p95 = adjusted_rand_score(y_wine, k_p95.labels_)


summary = pd.DataFrame({
'setup': ['Original (13f)', 'PCA-2', f'PCA-{n95}'],
'silhouette': [sil_orig, sil_p2, sil_p95],
'ARI_vs_true': [ari_orig, ari_p2, ari_p95]
})


print('Summary metrics:')
print(summary)


# Visuals
_plot_scatter(Xp2, k_p2.labels_, title='Clusters after PCA (2PC)')
_plot_scatter(PCA(n_components=n95).fit_transform(Xs)[:,:2], k_p95.labels_, title=f'Clusters after PCA ({n95}PC) - first 2 shown')


# If run as script, print available functions
if __name__ == '__main__':
print('This file defines functions task_1() .. task_20()')
print('Run them individually in an interactive environment (e.g., Jupyter).')