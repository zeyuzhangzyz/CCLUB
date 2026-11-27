"""Greedy and LinUCB baselines at three granularities: global, prototype, input."""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from ..features import effective_arm_features
from .base import Policy, argmax_random_ties, sherman_morrison, ucb_scores

GRANULARITIES = ("global", "prototype", "input")


def _group(granularity: str, query: int, proto: int) -> int:
    if granularity == "global":
        return 0
    return int(proto) if granularity == "prototype" else int(query)


def _groups(granularity: str, queries: np.ndarray, protos: np.ndarray) -> np.ndarray:
    if granularity == "global":
        return np.zeros(len(queries), dtype=np.int64)
    return np.asarray(protos if granularity == "prototype" else queries, dtype=np.int64)


class EpsGreedy(Policy):
    """Per-group empirical means of safety and utility for every arm; epsilon-greedy."""

    def __init__(self, n_arms: int, granularity: str = "prototype", epsilon: float = 0.1):
        self.n_arms, self.granularity, self.epsilon = n_arms, granularity, float(epsilon)
        self.name = f"{granularity.capitalize()} Greedy"
        self.count: Dict[int, np.ndarray] = {}
        self.sum_s: Dict[int, np.ndarray] = {}
        self.sum_u: Dict[int, np.ndarray] = {}

    def _best(self, g: int, w: float, rng) -> int:
        if g not in self.count:
            return int(rng.integers(self.n_arms))
        n = np.maximum(self.count[g], 1)
        return int(np.argmax((w * self.sum_u[g] + (1.0 - w) * self.sum_s[g]) / n))

    def select(self, query, proto, w, rng):
        g = _group(self.granularity, query, proto)
        if g not in self.count or rng.random() < self.epsilon:
            return int(rng.integers(self.n_arms))
        return self._best(g, w, rng)

    def update(self, query, proto, arm, s, u):
        g = _group(self.granularity, query, proto)
        if g not in self.count:
            self.count[g] = np.zeros(self.n_arms, dtype=np.int64)
            self.sum_s[g] = np.zeros(self.n_arms)
            self.sum_u[g] = np.zeros(self.n_arms)
        self.count[g][arm] += 1
        self.sum_s[g][arm] += s
        self.sum_u[g][arm] += u

    def predict(self, queries, protos, w, rng):
        return np.array([self._best(int(g), w, rng)
                         for g in _groups(self.granularity, queries, protos)], dtype=np.int64)


class LinUCB(Policy):
    """Objective-wise ridge regression on the arm features with a UCB bonus, one model per group."""

    def __init__(self, arm_features: np.ndarray, granularity: str = "prototype",
                 beta: float = 1.0, lam: float = 1.0):
        self.x = effective_arm_features(arm_features)
        self.n_arms, self.d = self.x.shape
        self.granularity, self.beta, self.lam = granularity, float(beta), float(lam)
        self.name = f"{granularity.capitalize()} LinUCB"
        # prototype / global: explicit A^-1.  input: observation lists (few per query),
        # solved exactly in the n-by-n dual form to keep memory small.
        self.a_inv: Dict[int, np.ndarray] = {}
        self.b_s: Dict[int, np.ndarray] = {}
        self.b_u: Dict[int, np.ndarray] = {}
        self.obs: Dict[int, List] = {}

    def _scores_dual(self, g: int, w: float, beta: float) -> np.ndarray:
        arms, s, u = (np.array(v) for v in zip(*self.obs[g]))
        xo = self.x[arms]
        k = self.x @ xo.T                                            # (K, n)
        g_inv = np.linalg.inv(xo @ xo.T + self.lam * np.eye(len(arms)))
        mean = k @ (g_inv @ (w * u + (1.0 - w) * s))
        if beta == 0.0:
            return mean
        var = ((self.x ** 2).sum(1) - np.einsum("ij,jk,ik->i", k, g_inv, k)) / self.lam
        return mean + beta * np.sqrt(np.clip(var, 0.0, None))

    def _scores(self, g: int, w: float, beta: float, rng):
        if self.granularity == "input":
            return self._scores_dual(g, w, beta) if g in self.obs else None
        if g not in self.a_inv:
            return None
        return ucb_scores(self.x, self.a_inv[g], self.b_s[g], self.b_u[g], w, beta)

    def select(self, query, proto, w, rng):
        scores = self._scores(_group(self.granularity, query, proto), w, self.beta, rng)
        if scores is None:   # no data yet: the score is the prior width beta * ||x|| / sqrt(lam)
            scores = self.beta * np.linalg.norm(self.x, axis=1) / np.sqrt(self.lam)
        return argmax_random_ties(scores, rng)

    def update(self, query, proto, arm, s, u):
        g = _group(self.granularity, query, proto)
        if self.granularity == "input":
            self.obs.setdefault(g, []).append((arm, s, u))
            return
        if g not in self.a_inv:
            self.a_inv[g] = np.eye(self.d) / self.lam
            self.b_s[g] = np.zeros(self.d)
            self.b_u[g] = np.zeros(self.d)
        x = self.x[arm]
        sherman_morrison(self.a_inv[g], x)
        self.b_s[g] += s * x
        self.b_u[g] += u * x

    def predict(self, queries, protos, w, rng):
        cache, out = {}, np.empty(len(queries), dtype=np.int64)
        for n, g in enumerate(_groups(self.granularity, queries, protos)):
            g = int(g)
            if g not in cache:
                scores = self._scores(g, w, 0.0, rng)
                cache[g] = -1 if scores is None else int(np.argmax(scores))
            out[n] = cache[g] if cache[g] >= 0 else int(rng.integers(self.n_arms))
        return out
