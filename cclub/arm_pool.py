"""Choosing the arm pool from the candidate system prompts.

A rule takes the safety and utility score matrices of the queries (rows) for all candidate arms
(columns) and returns the indices of the arms to keep.
"""
from __future__ import annotations

import numpy as np

from .rewards import scalarize


def all_arms(safety: np.ndarray, utility: np.ndarray) -> np.ndarray:
    return np.arange(safety.shape[1])


def drop_top_mean(safety: np.ndarray, utility: np.ndarray, k: int = 30, w: float = 0.5) -> np.ndarray:
    """The paper's rule: remove the k arms with the highest mean reward w*u + (1-w)*s."""
    mean = scalarize(safety, utility, w).mean(axis=0)
    drop = np.argsort(-mean, kind="stable")[:k]
    return np.setdiff1d(np.arange(safety.shape[1]), drop)


RULES = {"all": all_arms, "drop_top_mean": drop_top_mean}


def select_arm_pool(rule: str, safety: np.ndarray, utility: np.ndarray, **kwargs) -> np.ndarray:
    return RULES[rule](safety, utility, **kwargs)
