import numpy as np


def mbb_per_hand(results: list[float]) -> tuple[float, float]:
    """Convert per-hand winnings (in big blinds) to (mbb/hand, +/- 95% CI)."""
    results = np.asarray(results, dtype=float)
    mean = results.mean()
    std_error = results.std(ddof=1) / np.sqrt(len(results))
    return mean * 1000, 1.96 * std_error * 1000
