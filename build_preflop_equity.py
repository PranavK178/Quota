"""Precompute Monte Carlo preflop equity for all 169 canonical hand classes
and cache the result to cache/preflop_equity.pkl.
"""
import pickle
from pathlib import Path

import numpy as np

from abstraction.card_abstraction import all_preflop_classes, preflop_equity
from config import RANDOM_SEED

N_ROLLOUTS = 2000


def build_equity_table(n_rollouts: int = N_ROLLOUTS, seed: int = RANDOM_SEED) -> dict:
    rng = np.random.default_rng(seed)
    return {
        hand_class: preflop_equity(hand_class, n_rollouts, rng)
        for hand_class in all_preflop_classes()
    }


def main():
    table = build_equity_table()
    cache_dir = Path("cache")
    cache_dir.mkdir(exist_ok=True)
    out_path = cache_dir / "preflop_equity.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(table, f)
    print(f"wrote {len(table)} classes to {out_path}")


if __name__ == "__main__":
    main()
