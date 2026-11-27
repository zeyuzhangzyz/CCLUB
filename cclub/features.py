"""Arm features and query prototypes."""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans


def effective_arm_features(arm_features: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Coordinates of the arm features in an orthonormal basis of their span.

    With K arms and d > K the ridge statistics are rank-deficient.  Predictions, UCB widths and
    distances between ridge estimates are the same in the ambient space and in the span of the
    arm features (paper, "Effective arm-feature space"), so every linear policy works in the span.
    """
    x = np.asarray(arm_features, dtype=np.float64)
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    rank = int((s > tol * s[0]).sum())
    return x @ vt[:rank].T


def dual_feature_context(semantic: np.ndarray, safety: np.ndarray) -> np.ndarray:
    """z = [e ; h]: each feature is L2-normalised per query, then the two are concatenated."""
    def unit(x):
        x = np.asarray(x, dtype=np.float64)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return np.concatenate([unit(semantic), unit(safety)], axis=1)


def fit_prototypes(contexts: np.ndarray, n_prototypes: int, seed: int = 0) -> np.ndarray:
    """The map pi: k-means on the contexts; returns the prototype index of every query."""
    return KMeans(n_clusters=n_prototypes, random_state=seed, n_init=10).fit(contexts).labels_
