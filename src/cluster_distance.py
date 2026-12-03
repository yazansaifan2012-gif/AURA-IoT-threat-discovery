"""
[6] Cluster Distance
======================
Computes the Euclidean distance from each latent embedding to its nearest
learned cluster centroid. Points far from every "normal-behaviour" cluster
are geometrically anomalous in latent space -- a signal complementary to
raw reconstruction error.
"""

import numpy as np


def compute_cluster_distance(km, Z: np.ndarray) -> np.ndarray:
    """Returns, for each row of Z, the distance to the nearest centroid."""
    centroids = km.cluster_centers_  # (k, latent_dim)
    # (n, k) pairwise distances
    diffs = Z[:, None, :] - centroids[None, :, :]
    dists = np.sqrt(np.sum(diffs ** 2, axis=2))
    min_dist = dists.min(axis=1)
    assigned_cluster = dists.argmin(axis=1)
    return min_dist, assigned_cluster
