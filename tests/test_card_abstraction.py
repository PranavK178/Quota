import numpy as np
import pytest

from abstraction.card_abstraction import (
    all_preflop_classes,
    bucket_preflop,
    canonical_preflop,
    preflop_equity,
)
from config import NUM_PREFLOP_BUCKETS


def card(rank: int, suit: int) -> int:
    return rank * 4 + suit


def test_canonical_preflop_all_combos_map_to_169_classes():
    from itertools import combinations

    classes = {canonical_preflop(list(hole)) for hole in combinations(range(52), 2)}
    assert len(classes) == 169


@pytest.fixture(scope="module")
def small_equity_table():
    rng = np.random.default_rng(7)
    return {c: preflop_equity(c, 300, rng) for c in all_preflop_classes()}


def test_premium_pairs_top_bucket(small_equity_table):
    assert bucket_preflop([card(12, 0), card(12, 1)], small_equity_table) >= NUM_PREFLOP_BUCKETS - 2
    assert bucket_preflop([card(11, 0), card(11, 1)], small_equity_table) >= NUM_PREFLOP_BUCKETS - 2


def test_weak_hands_bottom_bucket(small_equity_table):
    assert bucket_preflop([card(5, 0), card(0, 1)], small_equity_table) <= 1  # 72o
    assert bucket_preflop([card(1, 0), card(0, 1)], small_equity_table) <= 1  # 32o
