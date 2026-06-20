import numpy as np

from abstraction.card_abstraction import hand_strength_features


def card(rank: int, suit: int) -> int:
    return rank * 4 + suit


def test_flush_draw_has_larger_variance_gap_than_top_pair():
    rng = np.random.default_rng(2)

    # Nut flush draw on the flop.
    flush_draw_hole = [card(12, 0), card(4, 0)]
    flush_draw_board = [card(2, 0), card(7, 0), card(9, 1)]
    hs_draw, hs2_draw = hand_strength_features(flush_draw_hole, flush_draw_board, 5000, rng)

    # Made top pair on a dry board.
    top_pair_hole = [card(10, 1), card(9, 2)]
    top_pair_board = [card(10, 0), card(2, 1), card(5, 2)]
    hs_pair, hs2_pair = hand_strength_features(top_pair_hole, top_pair_board, 5000, rng)

    gap_draw = hs_draw - hs2_draw
    gap_pair = hs_pair - hs2_pair

    assert gap_draw > gap_pair
