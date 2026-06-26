"""Run full CFR+ training for CFR_ITERATIONS and save the resulting average
strategy.
"""
import time

import numpy as np

from abstraction.abstraction import Abstraction
from config import CFR_ITERATIONS, CFR_LIVE_ROLLOUTS, CHECKPOINT_EVERY, RANDOM_SEED
from solver.strategy import save_strategy
from solver.training import run_cfr_training


def main():
    rng = np.random.default_rng(RANDOM_SEED)
    abstraction = Abstraction.load(rng, n_rollouts=CFR_LIVE_ROLLOUTS)

    start = time.time()
    info_sets = run_cfr_training(
        iterations=CFR_ITERATIONS,
        abstraction=abstraction,
        rng=rng,
        checkpoint_every=CHECKPOINT_EVERY,
    )
    elapsed = time.time() - start

    save_strategy(info_sets, "checkpoints/final_strategy.pkl")

    print(f"trained {CFR_ITERATIONS} iterations in {elapsed:.1f}s")
    print(f"info sets: {len(info_sets)}")
    print("saved checkpoints/final_strategy.pkl")


if __name__ == "__main__":
    main()
