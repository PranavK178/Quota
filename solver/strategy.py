import pickle

import numpy as np

from solver.info_set import InfoSet


def save_strategy(info_sets: dict[str, InfoSet], path: str) -> None:
    """Pickle-dump the full info_sets dict (regrets and strategy sums)."""
    with open(path, "wb") as f:
        pickle.dump(info_sets, f)


def load_strategy(path: str) -> dict[str, InfoSet]:
    with open(path, "rb") as f:
        return pickle.load(f)


def export_average_strategy(info_sets: dict[str, InfoSet]) -> dict[str, np.ndarray]:
    """Map every info set to its time-averaged (converged) strategy."""
    return {key: info_set.average_strategy() for key, info_set in info_sets.items()}
