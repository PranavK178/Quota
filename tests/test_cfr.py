import numpy as np

from abstraction.abstraction import Abstraction
from config import CFR_LIVE_ROLLOUTS
from game.betting import BettingState
from game.deck import Deck
from game.game_tree import GameState
from solver.cfr import cfr


def test_cfr_runs_and_produces_valid_strategies():
    rng = np.random.default_rng(0)
    abstraction = Abstraction.load(rng, n_rollouts=CFR_LIVE_ROLLOUTS)
    info_sets = {}

    for _ in range(100):
        deck = Deck(rng)
        deck.shuffle()
        hole = [deck.deal(2), deck.deal(2)]
        state = GameState(BettingState.initial(), [], hole, "")
        cfr(state, [1.0, 1.0], abstraction, info_sets)

    assert len(info_sets) > 0
    for info_set in info_sets.values():
        strategy = info_set.current_strategy()
        assert abs(strategy.sum() - 1.0) < 1e-9
