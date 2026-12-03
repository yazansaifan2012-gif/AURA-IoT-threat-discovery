"""
[5] MiniBatch KMeans
======================
Clusters the latent embeddings of (mostly) normal traffic into k behavioral
clusters using scikit-learn's MiniBatchKMeans (scalable to large IoT traffic
volumes).

K selection combines two criteria:
  * Silhouette score (unsupervised geometric separation) -- always available.
  * Cluster purity (majority-class fraction per cluster, using validation
    labels) -- used whenever labels are available, since a high-silhouette
    clustering can still mix attack traffic into "normal" clusters if
    attacks happen to be geometrically compact. Purity directly measures
    whether clusters are behaviorally meaningful, which is what
    cluster-distance scoring actually depends on.
"""

import os
import json
import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score


def cluster_purity(labels: np.ndarray, y_true: np.ndarray) -> dict:
    """Per-cluster majority-class fraction, and an overall weighted purity
    score (higher = clusters are behaviorally homogeneous)."""
    purities, sizes = {}, {}
    for c in np.unique(labels):
        mask = labels == c
        if mask.sum() == 0:
            continue
        majority_frac = max((y_true[mask] == 0).mean(), (y_true[mask] == 1).mean())
        purities[int(c)] = float(majority_frac)
        sizes[int(c)] = int(mask.sum())
    total = sum(sizes.values()) + 1e-12
    weighted_purity = sum(purities[c] * sizes[c] for c in purities) / total
    return {"per_cluster_purity": purities, "cluster_sizes": sizes,
            "weighted_purity": float(weighted_purity)}


def select_k(Z: np.ndarray, k_grid=(2, 3, 4, 5, 6, 8, 10, 12), sample_size: int = 5000,
             seed: int = 42, y_ref: np.ndarray = None, purity_weight: float = 0.5):
    """If y_ref (labels aligned to Z) is provided, K is chosen to maximize
    a composite score = (1 - purity_weight) * silhouette + purity_weight *
    weighted_purity. Otherwise falls back to pure silhouette (fully
    unsupervised deployment)."""
    best_k, best_score = k_grid[0], -1.0
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Z), size=min(sample_size, len(Z)), replace=False)
    Z_sample = Z[idx]
    y_sample = y_ref[idx] if y_ref is not None else None

    diagnostics = {}
    for k in k_grid:
        km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=10, batch_size=256)
        labels = km.fit_predict(Z_sample)
        if len(set(labels)) < 2:
            continue
        sil = silhouette_score(Z_sample, labels)
        if y_sample is not None:
            purity = cluster_purity(labels, y_sample)["weighted_purity"]
            score = (1 - purity_weight) * sil + purity_weight * purity
        else:
            purity = None
            score = sil
        diagnostics[k] = {"silhouette": float(sil), "purity": purity, "composite": float(score)}
        if score > best_score:
            best_k, best_score = k, score
    return best_k, diagnostics


def fit_minibatch_kmeans(Z: np.ndarray, k: int = None, artifacts_dir: str = "models",
                          seed: int = 42, y_ref: np.ndarray = None):
    if k is None:
        k, diagnostics = select_k(Z, y_ref=y_ref)
        print(f"[Clustering] Selected k={k} via composite silhouette+purity search:")
        for kk, d in diagnostics.items():
            print(f"    k={kk}: silhouette={d['silhouette']:.3f} "
                  f"purity={d['purity']} composite={d['composite']:.3f}")
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=10, batch_size=256)
    km.fit(Z)

    os.makedirs(artifacts_dir, exist_ok=True)
    joblib.dump(km, os.path.join(artifacts_dir, "kmeans.joblib"))
    with open(os.path.join(artifacts_dir, "kmeans_config.json"), "w") as f:
        json.dump({"k": k}, f, indent=2)
    return km


def load_kmeans(artifacts_dir: str = "models"):
    return joblib.load(os.path.join(artifacts_dir, "kmeans.joblib"))
