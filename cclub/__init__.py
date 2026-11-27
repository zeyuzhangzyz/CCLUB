"""CCLUB: online routing of queries to system prompts for a frozen LLM."""
from .bandits.base import Policy, RandomPolicy
from .bandits.baselines import EpsGreedy, LinUCB
from .bandits.cclub import CCLUB

__all__ = ["CCLUB", "LinUCB", "EpsGreedy", "RandomPolicy", "Policy"]
__version__ = "0.1.0"
