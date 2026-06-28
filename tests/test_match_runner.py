import numpy as np

from agents.random_agent import RandomAgent
from eval.match_runner import run_match
from eval.metrics import mbb_per_hand


def test_random_vs_random_has_no_positional_bias():
    rng = np.random.default_rng(0)
    results = run_match(RandomAgent(), RandomAgent(), 50_000, rng)

    mean_mbb, ci = mbb_per_hand(results)
    assert abs(mean_mbb) <= ci
