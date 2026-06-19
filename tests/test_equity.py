import numpy as np

from abstraction.card_abstraction import preflop_equity


def test_aa_strong_favorite():
    rng = np.random.default_rng(42)
    assert preflop_equity("AA", 2000, rng) > 0.80


def test_72o_weak():
    rng = np.random.default_rng(42)
    assert preflop_equity("72o", 2000, rng) < 0.40
