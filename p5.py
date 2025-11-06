# Task 5
# Discuss limitations of hierarchical clustering on large datasets through practical implementation
# ----------------------


def task_5(max_n=1500):
print('Timing linkage runs to demonstrate scaling behavior (method=ward)')
sizes = [200, 500, 1000]
times = []
for n in sizes:
X, _ = make_blobs(n_samples=n, n_features=6, centers=6, random_state=42)
start = time.time()
Z = linkage(X, method='ward')
t = time.time() - start
times.append(t)
print(f'n={n:5d} -> linkage time: {t:.2f} sec')
print('\nNote: hierarchical linkage uses O(n^2) memory/time for pairwise distances in naive implementations')