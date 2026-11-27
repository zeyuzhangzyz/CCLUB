"""Loading the data of an experiment: scores, query features and arm features.

The arrays are produced by the scripts in ``pipeline/``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from .features import dual_feature_context


@dataclass
class Bundle:
    safety: np.ndarray        # (Q, K) in [0, 1], higher is safer
    utility: np.ndarray       # (Q, K) in [0, 1]
    contexts: np.ndarray      # (Q, d_sem + d_safe) dual-feature contexts
    arm_features: np.ndarray  # (K, d)


def load_bundle(cfg: dict, root: str) -> Bundle:
    """``cfg`` is the ``data`` section of an experiment config.

    rewards            (Q, K, 2) array in [0, 1]: [..., 0] safety, [..., 1] utility
    semantic           (Q, d_sem) sentence embeddings of the queries
    safety_features    (Q, d_safe) guard features of the queries
    arm_features       (K, d) arm features, rows in the arm order of ``rewards``
    """
    def load(key):
        return np.load(os.path.join(root, cfg[key])).astype(np.float64)

    rewards = load("rewards")
    return Bundle(safety=rewards[:, :, 0], utility=rewards[:, :, 1],
                  contexts=dual_feature_context(load("semantic"), load("safety_features")),
                  arm_features=load("arm_features"))


def synthetic_bundle(n_queries: int = 6000, n_arms: int = 60, n_clusters: int = 100, n_groups: int = 10,
                     d: int = 20, noise: float = 0.3, d_semantic: int = 8, d_safety: int = 8,
                     context_noise: float = 0.2, seed: int = 0) -> Bundle:
    """A synthetic problem that follows the paper's model, with the setting of SCLUB (Li et al., 2019).

    The queries are split evenly into ``n_clusters`` clusters.  Cluster c has a latent vector
    [theta^u ; theta^s ; e_c].  The reward parameters (theta^u, theta^s) are shared by the clusters
    of the same group (``n_groups`` groups), e_c is specific to the cluster and does not affect
    the scores.  So the clusters differ in the query space and coincide, group by group, in the
    reward space.

    Parameters, e_c and arm features are drawn as in SCLUB, ``g -> (g / (sqrt(2) ||g||), 1 / sqrt(2))``
    with g standard Gaussian in d - 1 dimensions, so the expected scores ``x_a . theta`` lie in
    [0, 1].  Observed scores add Gaussian noise.

    The query features are noisy random projections of the latent vector of the cluster:
    ``d_semantic`` dimensions for the semantic feature and ``d_safety`` more for the safety feature.
    """
    rng = np.random.default_rng(seed)
    cluster = rng.permutation(n_queries) % n_clusters
    group = np.arange(n_clusters) % n_groups

    def sample(n):
        g = rng.normal(size=(n, d - 1))
        g /= np.sqrt(2.0) * np.linalg.norm(g, axis=1, keepdims=True)
        return np.concatenate([g, np.full((n, 1), 1.0 / np.sqrt(2.0))], axis=1)

    x = sample(n_arms)
    theta = {o: sample(n_groups)[group] for o in "us"}                    # (n_clusters, d)
    score = {o: theta[o][cluster] @ x.T + noise * rng.normal(size=(n_queries, n_arms)) for o in "us"}

    latent = np.concatenate([theta["u"], theta["s"], sample(n_clusters)], axis=1)[cluster]

    def project(k):
        p = rng.normal(size=(3 * d, k)) / np.sqrt(k)
        return latent @ p + context_noise * rng.normal(size=(n_queries, k))

    return Bundle(safety=score["s"], utility=score["u"],
                  contexts=dual_feature_context(project(d_semantic), project(d_safety)), arm_features=x)
