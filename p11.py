# Task 11
# Reconstruct original data from the reduced components and compare
# ----------------------


def task_11(n_components=2):
scaler = StandardScaler().fit(X_wine)
Xs = scaler.transform(X_wine)
pca = PCA(n_components=n_components).fit(Xs)
X_reduced = pca.transform(Xs)
X_recon = pca.inverse_transform(X_reduced)
X_back = scaler.inverse_transform(X_recon)
mse_per_feature = np.mean((X_wine - X_back)**2, axis=0)
mse_overall = np.mean((X_wine - X_back)**2)
print(f'Reconstruction MSE overall (n_components={n_components}): {mse_overall:.6f}')
print('MSE per feature:', np.round(mse_per_feature, 6))