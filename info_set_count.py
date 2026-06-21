"""Print the abstracted game's information-set count:

    NUM_PREFLOP_BUCKETS * NUM_POSTFLOP_BUCKETS^3 * (# distinct betting histories)

The number of distinct betting-history strings is computed by exhaustively
enumerating every legal action sequence through the betting tree (respecting
MAX_RAISES_PER_STREET on each street), not hand-counted.
"""
import itertools

from config import NUM_POSTFLOP_BUCKETS, NUM_PREFLOP_BUCKETS
from game.betting import BettingState
from game.game_tree import GameState

_STREET_BOARD_SIZE = {0: 0, 1: 3, 2: 4, 3: 5}


def enumerate_decision_histories() -> set[str]:
    """All distinct `state.history` values at which a player must act."""
    histories: set[str] = set()
    dummy_cards = itertools.count(4)  # hole cards use 0-3; content is irrelevant here
    dummy_hole = [[0, 1], [2, 3]]

    def recurse(state: GameState) -> None:
        if state.is_terminal():
            return
        if state.is_chance_node():
            needed = _STREET_BOARD_SIZE[state.betting.street] - len(state.board)
            cards = [next(dummy_cards) for _ in range(needed)]
            recurse(state.deal_cards(cards))
            return
        histories.add(state.history)
        for action in state.legal_actions():
            recurse(state.apply_action(action))

    recurse(GameState(BettingState.initial(), [], dummy_hole, ""))
    return histories


def main() -> int:
    num_histories = len(enumerate_decision_histories())
    total = NUM_PREFLOP_BUCKETS * NUM_POSTFLOP_BUCKETS**3 * num_histories
    print(f"distinct betting histories: {num_histories}")
    print(f"NUM_PREFLOP_BUCKETS={NUM_PREFLOP_BUCKETS} * "
          f"NUM_POSTFLOP_BUCKETS^3={NUM_POSTFLOP_BUCKETS**3} * "
          f"{num_histories} histories = {total}")
    return total


if __name__ == "__main__":
    main()
