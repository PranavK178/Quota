"""Evaluate the trained CFRAgent against HeuristicAgent over 50,000+ hands
and save the result to results/vs_heuristic.json.
"""
import json
from pathlib import Path

import numpy as np

from abstraction.abstraction import Abstraction
from agents.cfr_agent import CFRAgent
from agents.heuristic_agent import HeuristicAgent
from config import CFR_LIVE_ROLLOUTS, RANDOM_SEED
from eval.match_runner import run_match
from eval.metrics import mbb_per_hand

N_HANDS = 50_000


def main():
    rng = np.random.default_rng(RANDOM_SEED)
    abstraction = Abstraction.load(rng, n_rollouts=CFR_LIVE_ROLLOUTS)
    cfr_agent = CFRAgent("checkpoints/final_strategy.pkl", abstraction)
    heuristic_agent = HeuristicAgent(abstraction.preflop_equity_table, n_rollouts=CFR_LIVE_ROLLOUTS)

    results = run_match(cfr_agent, heuristic_agent, N_HANDS, rng)
    mean_mbb, ci = mbb_per_hand(results)

    Path("results").mkdir(exist_ok=True)
    with open("results/vs_heuristic.json", "w") as f:
        json.dump(
            {"opponent": "heuristic", "n_hands": N_HANDS, "mbb_per_hand": mean_mbb, "ci_95": ci},
            f,
            indent=2,
        )

    print(f"CFRAgent vs HeuristicAgent over {N_HANDS} hands: {mean_mbb:.1f} +/- {ci:.1f} mbb/hand")


if __name__ == "__main__":
    main()
