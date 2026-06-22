import numpy as np


class InfoSet:
    """Accumulated regret and strategy for one CFR information set."""

    def __init__(self, num_actions: int):
        self.regret_sum = np.zeros(num_actions)
        self.strategy_sum = np.zeros(num_actions)
