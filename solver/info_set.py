import numpy as np


class InfoSet:
    """Accumulated regret and strategy for one CFR information set."""

    def __init__(self, num_actions: int):
        self.regret_sum = np.zeros(num_actions)
        self.strategy_sum = np.zeros(num_actions)

    def current_strategy(self) -> np.ndarray:
        """Regret-matching strategy for this iteration: regrets normalized
        to a distribution, or uniform if all regrets are non-positive."""
        pos = np.maximum(self.regret_sum, 0)
        total = pos.sum()
        return pos / total if total > 0 else np.full(len(pos), 1 / len(pos))

    def average_strategy(self) -> np.ndarray:
        """The time-averaged strategy that converges to a Nash equilibrium."""
        total = self.strategy_sum.sum()
        return (
            self.strategy_sum / total
            if total > 0
            else np.full(len(self.strategy_sum), 1 / len(self.strategy_sum))
        )
