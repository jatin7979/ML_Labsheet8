# Task 14
# Combine PCA with a classification algorithm and observe impact on accuracy
# ----------------------


def task_14(n_components=None):
scaler = StandardScaler().fit(X_wine)
Xs = scaler.transform(X_wine)


# baseline classifier on original scaled data
Xtr, Xte, ytr, yte = train_test_split(Xs, y_wine, stratify=y_wine, random_state=42, test_size=0.25)
clf = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
acc_orig = accuracy_score(yte, clf.predict(Xte))


# PCA-reduced classifier
if n_components is None:
# choose components for 95% if not specified
p_all = PCA().fit(Xs)
cum = np.cumsum(p_all.explained_variance_ratio_)
n_components = np.searchsorted(cum, 0.95) + 1
pca = PCA(n_components=n_components).fit(Xs)
Xp = pca.transform(Xs)
Xtr_p, Xte_p, ytr_p, yte_p = train_test_split(Xp, y_wine, stratify=y_wine, random_state=42, test_size=0.25)
clf2 = LogisticRegression(max_iter=1000).fit(Xtr_p, ytr_p)
acc_pca = accuracy_score(yte_p, clf2.predict(Xte_p))


print('Logistic Regression accuracy (original scaled): %.4f' % acc_orig)
print('Logistic Regression accuracy (PCA %d components): %.4f' % (n_components, acc_pca))