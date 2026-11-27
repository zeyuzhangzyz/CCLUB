"""Replay of logged scores: online routing, warm start and the offline suboptimality gap."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np

from .bandits.base import Policy
from .rewards import scalarize


@dataclass
class Environment:
    """Scores of every (query, arm) pair of the pool and the prototype of every query.

    Arrays are indexed by the global query id; columns are the arms of the pool.
    """

    safety: np.ndarray      # (Q, K)
    utility: np.ndarray     # (Q, K)
    protos: np.ndarray      # (Q,)

    @property
    def n_arms(self) -> int:
        return int(self.safety.shape[1])


def offline_gap(policy: Policy, env: Environment, test_queries: np.ndarray, w: float,
                rng: np.random.Generator) -> float:
    """Gap_N = mean over test queries of mu(a*) - mu(a), a chosen without test-time updates."""
    r = scalarize(env.safety[test_queries], env.utility[test_queries], w)
    arms = policy.predict(test_queries, env.protos[test_queries], w, rng)
    return float((r.max(1) - r[np.arange(len(test_queries)), arms]).mean())


def run_trace(policy: Policy, env: Environment, stream: np.ndarray, w_stream: np.ndarray, *,
              rng: np.random.Generator, warm_start: Optional[Dict[str, np.ndarray]] = None,
              checkpoints: Sequence[int] = (), test_queries: Optional[np.ndarray] = None,
              test_w: float = 0.5) -> Dict[str, np.ndarray]:
    """Run ``policy`` on the query stream.

    ``warm_start`` = {"queries", "arms"}: logged pairs whose scores are revealed to the
    policy before round 1; they update the statistics and are not counted in reward or regret.
    At every round count in ``checkpoints`` the offline gap is measured on ``test_queries``,
    with its own random stream, so the checkpoints do not change the online trajectory.
    """
    eval_seed = int(rng.integers(2 ** 32))

    def gap(step):
        return step, offline_gap(policy, env, test_queries, test_w, np.random.default_rng([eval_seed, step]))

    if warm_start is not None:
        q, a = warm_start["queries"], warm_start["arms"]
        policy.fit(q, env.protos[q], a, env.safety[q, a], env.utility[q, a])

    T = len(stream)
    reward, safety, utility, regret = (np.zeros(T) for _ in range(4))
    components = np.zeros(T, dtype=np.int64)
    gaps = []
    check = set(int(c) for c in checkpoints)
    if 0 in check and test_queries is not None:
        gaps.append(gap(0))

    for t in range(T):
        q, w = int(stream[t]), float(w_stream[t])
        p = int(env.protos[q])
        a = policy.select(q, p, w, rng)
        s, u = float(env.safety[q, a]), float(env.utility[q, a])
        mu = scalarize(env.safety[q], env.utility[q], w)
        reward[t], safety[t], utility[t] = mu[a], s, u
        regret[t] = mu.max() - mu[a]
        policy.update(q, p, a, s, u)
        components[t] = getattr(policy, "n_components", 0)
        if (t + 1) in check and test_queries is not None:
            gaps.append(gap(t + 1))

    return {
        "cum_reward": reward.cumsum(), "cum_safety": safety.cumsum(),
        "cum_utility": utility.cumsum(), "cum_regret": regret.cumsum(),
        "n_components": components, "final_components": getattr(policy, "n_components", 0),
        "gap_steps": np.array([g[0] for g in gaps], dtype=np.int64),
        "gap": np.array([g[1] for g in gaps]),
    }
