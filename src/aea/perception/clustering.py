"""Estimate candidate cluster count without a hidden class count."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def cluster(features: np.ndarray, method="dpmeans", radius=.45, k=None, seed=42):
    if not len(features):
        return np.empty(0, dtype=int), 0, np.empty((0, features.shape[1]))
    if len(features) == 1:
        return np.array([0]), 1, features.copy()
    if method == "hdbscan":
        try:
            from sklearn.cluster import HDBSCAN
            labels = HDBSCAN(min_cluster_size=3, allow_single_cluster=True).fit_predict(features)
        except ImportError:
            return cluster(features, "kmeans", radius, k, seed)
    elif method == "kmeans":
        if k is None:
            unique = len(np.unique(features, axis=0))
            choices = range(2, min(10, len(features)-1, unique)+1)
            fits = [(KMeans(n_clusters=n, n_init=5, random_state=seed).fit(features)) for n in choices]
            fits = [fit for fit in fits if 1 < len(np.unique(fit.labels_)) < len(features)]
            labels = max(fits, key=lambda fit: silhouette_score(features, fit.labels_,
                                                                 sample_size=min(500, len(features)),
                                                                 random_state=seed)).labels_ if fits else np.zeros(len(features), int)
        else:
            labels = KMeans(n_clusters=min(k, len(features)), n_init=5, random_state=seed).fit_predict(features)
    elif method == "dpmeans":
        if radius <= 0:
            raise ValueError("Cluster radius must be positive")
        centers = [features[0].copy()]
        for sample in features[1:]:
            if np.min(np.linalg.norm(np.asarray(centers)-sample, axis=1)) > radius:
                centers.append(sample.copy())
        for _ in range(8):
            labels = ((features[:, None]-np.asarray(centers)[None])**2).sum(2).argmin(1)
            active = np.unique(labels)
            new_centers = [features[labels == group].mean(0) for group in active]
            if len(centers) == len(new_centers) and np.allclose(centers, new_centers):
                break
            centers = new_centers
    else:
        raise ValueError(f"Unknown clustering method: {method}")
    ids = [value for value in np.unique(labels) if value >= 0]
    centers = np.array([features[labels == n].mean(0) for n in ids]).reshape(-1, features.shape[1])
    stable = {old: new for new, old in enumerate(ids)}
    labels = np.array([stable.get(value, -1) for value in labels])
    return labels, len(ids), centers


def hungarian(overlap: np.ndarray):
    """Return positive-evidence assignments only."""
    rows, columns = linear_sum_assignment(overlap, maximize=True)
    return [(int(row), int(col)) for row, col in zip(rows, columns) if overlap[row, col] > 0]
