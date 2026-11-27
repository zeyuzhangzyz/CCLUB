"""Consensus Clustering LinUCB Bandit (CCLUB), Algorithm 1 of the paper."""
from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import connected_components

from ..features import effective_arm_features
from .base import Policy, argmax_random_ties, sherman_morrison, ucb_scores


class CCLUB(Policy):
    """Prototype-level LinUCB that pools the prototypes connected in G^u ∩ G^s.

    Each prototype keeps ridge statistics per objective.  Two graphs over the prototypes, one
    per objective, start complete; the edge (i, j) of the graph of objective o is deleted when
    ``||theta_i^o - theta_j^o|| > rho_i + rho_j``.  A query routed to prototype i is served with
    the pooled statistics of the connected component of i in the intersection graph
    (``pooling="components"``, Algorithm 1) or of i and its direct neighbours
    (``pooling="neighbors"``).

    Parameters
    ----------
    arm_features : (K, d) array.
    n_prototypes : number of prototypes N.
    beta : UCB coefficient.
    lam : ridge regulariser lambda.
    T0 : number of initial rounds in which the arm is drawn uniformly at random.
    radius : the confidence radius rho of the edge test.
        ``"sclub"``: ``sqrt((1 + log(1 + T_i)) / (1 + T_i))``, the width of CLUB / SCLUB
        (Gentile et al., 2014; Li et al., 2019).
        ``"paper"``: ``[sigma * sqrt(2 log(2N/delta) + d log(1 + T_i L^2 / (lam d))) + sqrt(lam)]
        / sqrt(lam + lambda_x / 2 * T_i)``, the radius of the analysis.
    radius_scale : multiplier on rho.
    pooling : ``"components"`` pools the connected component of the prototype.  ``"neighbors"``
        pools the prototype with the prototypes it still shares an edge with, so two prototypes
        whose edge was deleted never share data, even if a path of other prototypes links them.
    graph_mode : ``intersection`` (CCLUB), ``utility_only`` / ``safety_only`` (single-graph
        ablations) or ``none`` (no pooling, i.e. Prototype LinUCB).
    """

    name = "CCLUB"

    def __init__(self, arm_features: np.ndarray, n_prototypes: int, *, beta: float = 1.0,
                 lam: float = 1.0, T0: int = 0, radius: str = "sclub", radius_scale: float = 1.0,
                 sigma: float = 1.0, delta: float = 0.1, pooling: str = "components",
                 graph_mode: str = "intersection"):
        self.x = effective_arm_features(arm_features)
        self.n_arms, self.d = self.x.shape
        self.n = int(n_prototypes)
        self.beta, self.lam, self.T0 = float(beta), float(lam), int(T0)
        self.radius, self.radius_scale = radius, float(radius_scale)
        self.sigma, self.delta = float(sigma), float(delta)
        self.pooling, self.graph_mode = pooling, graph_mode

        self.L = float(np.linalg.norm(self.x, axis=1).max())
        self.lambda_x = float(np.linalg.eigvalsh(self.x.T @ self.x / self.n_arms)[0])

        self.M = np.zeros((self.n, self.d, self.d))                          # sum of x x^T per prototype
        self.a_inv = np.tile(np.eye(self.d) / self.lam, (self.n, 1, 1))      # (lam I + M_i)^-1
        self.b = {o: np.zeros((self.n, self.d)) for o in "us"}
        self.theta = {o: np.zeros((self.n, self.d)) for o in "us"}
        self.T = np.zeros(self.n, dtype=np.int64)
        self.t = 0

        complete = ~np.eye(self.n, dtype=bool)
        if graph_mode == "none":
            complete = np.zeros((self.n, self.n), dtype=bool)
        self.adj = {o: complete.copy() for o in "us"}
        self._stats = {}
        self._rebuild_components()

    # ----- graph -----------------------------------------------------------

    def graph(self) -> np.ndarray:
        """Adjacency matrix of the graph used for pooling."""
        if self.graph_mode == "utility_only":
            return self.adj["u"]
        if self.graph_mode == "safety_only":
            return self.adj["s"]
        return self.adj["u"] & self.adj["s"]

    def _rebuild_components(self) -> None:
        """Connected components and their pooled statistics (A_V^-1, b_V^s, b_V^u)."""
        _, self.label = connected_components(self.graph(), directed=False)
        members = {}
        for i, c in enumerate(self.label):
            members.setdefault(int(c), []).append(i)
        self.members = {c: tuple(m) for c, m in members.items()}
        stats = {}
        for m in self.members.values():
            if m in self._stats:              # component unchanged: its statistics are up to date
                stats[m] = self._stats[m]
            else:
                idx = list(m)
                a_inv = np.linalg.inv(self.lam * np.eye(self.d) + self.M[idx].sum(0))
                stats[m] = (a_inv, self.b["s"][idx].sum(0), self.b["u"][idx].sum(0))
        self._stats = stats

    @property
    def n_components(self) -> int:
        return len(self.members)

    def _rho(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        if self.radius == "sclub":
            rho = np.sqrt((1.0 + np.log1p(t)) / (1.0 + t))
        else:
            num = (self.sigma * np.sqrt(2.0 * np.log(2.0 * self.n / self.delta)
                                        + self.d * np.log1p(t * self.L ** 2 / (self.lam * self.d)))
                   + np.sqrt(self.lam))
            rho = num / np.sqrt(self.lam + 0.5 * self.lambda_x * t)
        return self.radius_scale * rho

    def _refine_edges(self, i: int) -> bool:
        """Delete the edges of prototype i that fail the test; True if the pooling graph changed.

        Only neighbours that have been observed are tested.
        """
        before = self.graph()[i].copy()
        for o in "us":
            nbrs = np.flatnonzero(self.adj[o][i] & (self.T > 0))
            dist = np.linalg.norm(self.theta[o][nbrs] - self.theta[o][i], axis=1)
            cut = nbrs[dist > self._rho(self.T[i]) + self._rho(self.T[nbrs])]
            self.adj[o][i, cut] = False
            self.adj[o][cut, i] = False
        return bool((before != self.graph()[i]).any())

    # ----- policy ----------------------------------------------------------

    def _component_stats(self, proto: int):
        return self._stats[self.members[int(self.label[proto])]]

    def _pooled_stats(self, proto: int):
        """(A^-1, b^s, b^u) used to serve a query of this prototype."""
        if self.pooling == "components":
            return self._component_stats(proto)
        idx = np.append(np.flatnonzero(self.graph()[proto]), proto)
        a_inv = np.linalg.inv(self.lam * np.eye(self.d) + self.M[idx].sum(0))
        return a_inv, self.b["s"][idx].sum(0), self.b["u"][idx].sum(0)

    def select(self, query, proto, w, rng):
        if self.t < self.T0:
            return int(rng.integers(self.n_arms))
        a_inv, b_s, b_u = self._pooled_stats(proto)
        return argmax_random_ties(ucb_scores(self.x, a_inv, b_s, b_u, w, self.beta), rng)

    def update(self, query, proto, arm, s, u):
        i, x = int(proto), self.x[arm]
        self.t += 1
        self.T[i] += 1
        self.M[i] += np.outer(x, x)
        sherman_morrison(self.a_inv[i], x)
        self.b["s"][i] += s * x
        self.b["u"][i] += u * x
        for o in "us":
            self.theta[o][i] = self.a_inv[i] @ self.b[o][i]

        a_inv, b_s, b_u = self._component_stats(i)      # pooled statistics, updated in place
        sherman_morrison(a_inv, x)
        b_s += s * x
        b_u += u * x

        if self._refine_edges(i):
            self._rebuild_components()

    def fit(self, queries, protos, arms, s, u):
        """Warm start: add all logged tuples to the statistics, then test every edge once."""
        x = self.x[arms]
        np.add.at(self.T, protos, 1)
        np.add.at(self.M, protos, x[:, :, None] * x[:, None, :])
        np.add.at(self.b["s"], protos, s[:, None] * x)
        np.add.at(self.b["u"], protos, u[:, None] * x)
        self.a_inv = np.linalg.inv(self.lam * np.eye(self.d) + self.M)
        for o in "us":
            self.theta[o] = np.einsum("nij,nj->ni", self.a_inv, self.b[o])
        for i in np.flatnonzero(self.T > 0):
            self._refine_edges(i)
        self._stats = {}
        self._rebuild_components()

    def predict(self, queries, protos, w, rng):
        best = {p: int(np.argmax(ucb_scores(self.x, *self._pooled_stats(p), w, 0.0)))
                for p in set(map(int, protos))}
        return np.array([best[int(p)] for p in protos], dtype=np.int64)
