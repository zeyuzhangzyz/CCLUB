"""The evaluation protocol of the paper.

One query pool serves every purpose: the arm pool is chosen on it, the prototypes are fitted on
it, the online stream is resampled from it and the evaluation queries are drawn from it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .arm_pool import select_arm_pool
from .data import Bundle
from .features import fit_prototypes
from .simulate import Environment


@dataclass
class Task:
    """Everything a seed of an experiment needs."""

    env: Environment
    arm_features: np.ndarray           # features of the pool arms
    arm_pool: np.ndarray               # indices of the pool arms among the candidates
    n_prototypes: int
    test_queries: np.ndarray           # queries of the offline gap


def build_task(bundle: Bundle, cfg: dict, seed: int) -> Task:
    """``cfg`` is the ``protocol`` section of an experiment config."""
    n_queries = bundle.safety.shape[0]
    rng = np.random.default_rng([seed, 7])
    test = rng.choice(n_queries, size=int(cfg["n_test"]), replace=False)

    pool_cfg = dict(cfg["arm_pool"])
    arms = select_arm_pool(pool_cfg.pop("rule"), bundle.safety, bundle.utility, **pool_cfg)

    n_prototypes = int(cfg["prototypes"]["n"])
    protos = fit_prototypes(bundle.contexts, n_prototypes)

    env = Environment(safety=bundle.safety[:, arms], utility=bundle.utility[:, arms], protos=protos)
    return Task(env=env, arm_features=bundle.arm_features[arms], arm_pool=arms,
                n_prototypes=n_prototypes, test_queries=test)


def draw_streams(task: Task, rounds: int, w: float, seed: int, t_off: int = 0):
    """Query stream, weight stream and warm-start pairs shared by all policies of a seed."""
    rng = np.random.default_rng([seed, 11])
    n_queries = task.env.safety.shape[0]
    stream = rng.choice(n_queries, size=rounds, replace=True)
    w_stream = np.full(rounds, float(w))
    warm = None
    if t_off > 0:
        warm = {"queries": rng.choice(n_queries, size=t_off, replace=True),
                "arms": rng.integers(task.env.n_arms, size=t_off)}
    return stream, w_stream, warm
