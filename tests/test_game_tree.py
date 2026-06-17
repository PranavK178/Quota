from game.betting import BettingState
from game.game_tree import GameState, first_to_act


def card(rank: int, suit: int) -> int:
    return rank * 4 + suit


def check_down(state: GameState, streets_of_cards: list[list[int]]) -> GameState:
    """Check/call every street to showdown, dealing `streets_of_cards` at
    each chance node encountered along the way."""
    card_iter = iter(streets_of_cards)
    while not state.is_terminal():
        if state.is_chance_node():
            state = state.deal_cards(next(card_iter))
        else:
            state = state.apply_action("call")
    return state


def new_state(hole_cards):
    return GameState(BettingState.initial(), [], hole_cards, "")


def test_showdown_win():
    # p0 holds AA, p1 holds 72o; board favors neither into a straight/flush.
    hole = [[card(12, 0), card(12, 1)], [card(5, 0), card(0, 1)]]
    board = [card(8, 2), card(3, 0), card(10, 3), card(1, 2), card(6, 0)]
    state = check_down(new_state(hole), [board[:3], board[3:4], board[4:5]])

    assert state.is_terminal()
    assert not state.betting.folded
    assert state.betting.contributions == [2, 2]
    assert state.utility(0) == 2
    assert state.utility(1) == -2
    assert state.utility(0) + state.utility(1) == 0


def test_showdown_split():
    # Community cards alone make the nut straight flush for both players.
    hole = [[card(0, 1), card(1, 1)], [card(0, 2), card(1, 2)]]
    board = [card(5, 3), card(6, 3), card(7, 3), card(8, 0), card(9, 0)]
    state = check_down(new_state(hole), [board[:3], board[3:4], board[4:5]])

    assert state.is_terminal()
    assert not state.betting.folded
    assert state.betting.contributions == [2, 2]
    assert state.utility(0) == 0
    assert state.utility(1) == 0


def test_preflop_fold():
    hole = [[card(0, 0), card(1, 0)], [card(2, 0), card(3, 0)]]
    state = new_state(hole)
    state = state.apply_action("raise")  # SB raises
    state = state.apply_action("fold")  # BB folds
    assert state.is_terminal()
    assert state.history == "rf"
    assert state.utility(0) == 2
    assert state.utility(1) == -2
    assert state.utility(0) + state.utility(1) == 0


def test_river_fold():
    hole = [[card(0, 0), card(1, 0)], [card(2, 0), card(3, 0)]]
    board = [card(8, 2), card(3, 1), card(10, 3), card(1, 2), card(6, 1)]
    state = new_state(hole)
    state = state.apply_action("call")  # SB calls
    state = state.apply_action("call")  # BB checks -> flop
    state = state.deal_cards(board[:3])
    state = state.apply_action("call")  # BB checks
    state = state.apply_action("call")  # SB checks -> turn
    state = state.deal_cards(board[3:4])
    state = state.apply_action("call")  # BB checks
    state = state.apply_action("call")  # SB checks -> river
    state = state.deal_cards(board[4:5])
    state = state.apply_action("raise")  # BB bets river
    state = state.apply_action("fold")  # SB folds

    assert state.is_terminal()
    assert state.betting.contributions == [2, 6]
    assert state.utility(0) == -2
    assert state.utility(1) == 2
    assert state.utility(0) + state.utility(1) == 0


def test_max_raise_cap_then_call():
    hole = [[card(12, 0), card(12, 1)], [card(5, 0), card(0, 1)]]
    board = [card(8, 2), card(3, 0), card(10, 3), card(1, 2), card(6, 0)]
    state = new_state(hole)
    for _ in range(4):
        assert "raise" in state.legal_actions()
        state = state.apply_action("raise")
    assert "raise" not in state.legal_actions()
    assert state.legal_actions() == ["fold", "call"]
    state = state.apply_action("call")  # closes preflop betting

    state = check_down(state, [board[:3], board[3:4], board[4:5]])

    assert state.is_terminal()
    assert state.betting.contributions == [10, 10]
    assert state.utility(0) == 10
    assert state.utility(1) == -10
    assert state.utility(0) + state.utility(1) == 0


def test_first_to_act_after_each_street_transition():
    # Preflop: button (0) acts first. Postflop streets: big blind (1) acts first.
    assert first_to_act(0) == 0
    assert first_to_act(1) == 1
    assert first_to_act(2) == 1
    assert first_to_act(3) == 1

    hole = [[card(12, 0), card(12, 1)], [card(5, 0), card(0, 1)]]
    board = [card(8, 2), card(3, 0), card(10, 3), card(1, 2), card(6, 0)]
    state = new_state(hole)
    assert state.to_act == first_to_act(0)

    state = state.apply_action("call").apply_action("call")  # -> flop
    assert state.is_chance_node()
    state = state.deal_cards(board[:3])
    assert state.to_act == first_to_act(state.betting.street) == 1

    state = state.apply_action("call").apply_action("call")  # -> turn
    state = state.deal_cards(board[3:4])
    assert state.to_act == first_to_act(state.betting.street) == 1

    state = state.apply_action("call").apply_action("call")  # -> river
    state = state.deal_cards(board[4:5])
    assert state.to_act == first_to_act(state.betting.street) == 1
