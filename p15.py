# Task 15
# Use PCA on text-based features (TF-IDF or Bag of Words) for dimensionality reduction
# ----------------------


def task_15():
tfidf = TfidfVectorizer(max_features=50)
Xtf = tfidf.fit_transform(_corpus).toarray()
print('TF-IDF shape:', Xtf.shape)
Xp = PCA(n_components=2).fit_transform(Xtf)
_plot_scatter(Xp, title='TF-IDF projected to 2 PCs')