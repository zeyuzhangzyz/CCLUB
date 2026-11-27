"""Common interface of the routing policies."""
from __future__ import annotations

import numpy as np


class Policy:
    """A policy routes a query to one arm (system prompt).

    ``query`` is the integer id of the query and ``proto`` its prototype
    pi(query).  Feedback is objective-wise: ``s`` (safety) and ``u`` (utility),
    both in [0, 1].  ``w`` is the weight on utility; the deployed reward is
    ``w * u + (1 - w) * s``.
    """

    name = "policy"

    def select(self, query: int, proto: int, w: float, rng: np.random.Generator) -> int:
        """Arm for the current round, using pre-update statistics."""
        raise NotImplementedError

    def update(self, query: int, proto: int, arm: int, s: float, u: float) -> None:
        raise NotImplementedError

    def fit(self, queries: np.ndarray, protos: np.ndarray, arms: np.ndarray,
            s: np.ndarray, u: np.ndarray) -> None:
        """Warm start on logged (query, arm, safety, utility) tuples."""
        for q, p, a, s_, u_ in zip(queries, protos, arms, s, u):
            self.update(int(q), int(p), int(a), float(s_), float(u_))

    def predict(self, queries: np.ndarray, protos: np.ndarray, w: float,
                rng: np.random.Generator) -> np.ndarray:
        """Greedy arms without exploration and without updates (offline gap)."""
        raise NotImplementedError


class RandomPolicy(Policy):
    name = "Random"

    def __init__(self, n_arms: int):
        self.n_arms = n_arms

    def select(self, query, proto, w, rng):
        return int(rng.integers(self.n_arms))

    def update(self, query, proto, arm, s, u):
        pass

    def predict(self, queries, protos, w, rng):
        return rng.integers(self.n_arms, size=len(queries))


def ucb_scores(x: np.ndarray, a_inv: np.ndarray, b_s: np.ndarray, b_u: np.ndarray,
               w: float, beta: float) -> np.ndarray:
    """w * UCB_u + (1 - w) * UCB_s for every arm.

    Both objectives observe the same arms, so they share ``a_inv`` and the
    exploration bonus ``beta * ||x||_{A^-1}``.
    """
    mean = x @ (a_inv @ (w * b_u + (1.0 - w) * b_s))
    if beta == 0.0:
        return mean
    width = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", x, a_inv, x), 0.0, None))
    return mean + beta * width


def argmax_random_ties(scores: np.ndarray, rng: np.random.Generator) -> int:
    """Index of the largest score; exact ties (e.g. before any feedback) are broken at random."""
    best = np.flatnonzero(scores >= scores.max() - 1e-12)
    return int(best[0]) if best.size == 1 else int(rng.choice(best))


def sherman_morrison(a_inv: np.ndarray, x: np.ndarray) -> None:
    """In-place update of A^-1 after A += x x^T."""
    v = a_inv @ x
    a_inv -= np.outer(v, v) / (1.0 + x @ v)
