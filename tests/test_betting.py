from config import MAX_RAISES_PER_STREET
from game.betting import BettingState


def test_four_raises_succeed_fifth_absent():
    state = BettingState.initial()
    for _ in range(MAX_RAISES_PER_STREET):
        assert "raise" in state.legal_actions()
        state = state.apply("raise")
    assert "raise" not in state.legal_actions()


def test_fold_absent_when_no_bet_outstanding():
    state = BettingState.initial().apply("call")  # button calls, BB to act, no bet facing BB
    assert "fold" not in state.legal_actions()


def test_fold_present_when_facing_a_bet():
    state = BettingState.initial()  # button faces the big blind
    assert "fold" in state.legal_actions()
