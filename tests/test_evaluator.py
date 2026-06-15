from game.evaluator import evaluate


def card(rank: int, suit: int) -> int:
    return rank * 4 + suit


def test_straight_flush_beats_quads():
    sf = [card(8, 0), card(9, 0), card(10, 0), card(11, 0), card(12, 0)]
    quads = [card(12, 0), card(12, 1), card(12, 2), card(12, 3), card(0, 0)]
    assert evaluate(sf) > evaluate(quads)


def test_quads_beats_full_house():
    quads = [card(11, 0), card(11, 1), card(11, 2), card(11, 3), card(0, 1)]
    full_house = [card(12, 0), card(12, 1), card(12, 2), card(11, 0), card(11, 1)]
    assert evaluate(quads) > evaluate(full_house)


def test_full_house_beats_flush():
    full_house = [card(11, 0), card(11, 1), card(11, 2), card(10, 0), card(10, 1)]
    flush = [card(0, 0), card(2, 0), card(4, 0), card(6, 0), card(8, 0)]
    assert evaluate(full_house) > evaluate(flush)


def test_flush_beats_straight():
    flush = [card(0, 0), card(2, 0), card(4, 0), card(6, 0), card(8, 0)]
    straight = [card(3, 0), card(4, 1), card(5, 2), card(6, 3), card(7, 0)]
    assert evaluate(flush) > evaluate(straight)


def test_straight_beats_trips():
    straight = [card(3, 0), card(4, 1), card(5, 2), card(6, 3), card(7, 0)]
    trips = [card(10, 0), card(10, 1), card(10, 2), card(0, 0), card(2, 0)]
    assert evaluate(straight) > evaluate(trips)


def test_trips_beats_two_pair():
    trips = [card(10, 0), card(10, 1), card(10, 2), card(0, 0), card(2, 0)]
    two_pair = [card(12, 0), card(12, 1), card(11, 0), card(11, 1), card(0, 0)]
    assert evaluate(trips) > evaluate(two_pair)


def test_two_pair_beats_pair():
    two_pair = [card(12, 0), card(12, 1), card(11, 0), card(11, 1), card(0, 0)]
    pair = [card(0, 0), card(0, 1), card(2, 0), card(4, 0), card(6, 0)]
    assert evaluate(two_pair) > evaluate(pair)


def test_pair_beats_high_card():
    pair = [card(0, 0), card(0, 1), card(2, 0), card(4, 0), card(6, 0)]
    high_card = [card(0, 0), card(2, 1), card(4, 2), card(6, 3), card(9, 0)]
    assert evaluate(pair) > evaluate(high_card)


def test_wheel_straight_is_lowest_straight():
    wheel = [card(12, 0), card(0, 1), card(1, 2), card(2, 3), card(3, 0)]
    six_high = [card(0, 0), card(1, 1), card(2, 2), card(3, 3), card(4, 0)]
    assert evaluate(wheel)[0] == 4
    assert evaluate(six_high)[0] == 4
    assert evaluate(six_high) > evaluate(wheel)


def test_same_category_tiebreak_flush_high_card():
    flush_ace_high = [card(12, 0), card(9, 0), card(7, 0), card(4, 0), card(0, 0)]
    flush_king_high = [card(11, 0), card(9, 0), card(7, 0), card(4, 0), card(0, 0)]
    assert evaluate(flush_ace_high)[0] == 5
    assert evaluate(flush_king_high)[0] == 5
    assert evaluate(flush_ace_high) > evaluate(flush_king_high)


def test_true_split_identical_best_five():
    board = [card(8, 0), card(9, 0), card(10, 0), card(11, 0), card(12, 0)]
    player_1 = board + [card(0, 1), card(1, 1)]
    player_2 = board + [card(2, 1), card(3, 1)]
    result_1 = evaluate(player_1)
    result_2 = evaluate(player_2)
    assert result_1 == result_2 == (8, 12)
