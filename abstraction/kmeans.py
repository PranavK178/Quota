import numpy as np


def kmeans(features: np.ndarray, k: int, n_iters: int, rng: np.random.Generator) -> np.ndarray:
    """From-scratch Lloyd's algorithm k-means.

    Initializes centroids from k random data points, then alternates
    assigning each row to its nearest centroid (Euclidean distance) and
    recomputing centroids as cluster means, until assignments stop changing
    or `n_iters` iterations have run. Returns a cluster label per row.
    """
    n_samples = features.shape[0]
    centroid_idx = rng.choice(n_samples, size=k, replace=False)
    centroids = features[centroid_idx].copy()
    labels = np.full(n_samples, -1, dtype=int)

    for _ in range(n_iters):
        distances = np.linalg.norm(features[:, None, :] - centroids[None, :, :], axis=2)
        new_labels = np.argmin(distances, axis=1)

        if np.array_equal(new_labels, labels):
            break
        labels = new_labels

        for cluster in range(k):
            mask = labels == cluster
            if mask.any():
                centroids[cluster] = features[mask].mean(axis=0)

    return labels
