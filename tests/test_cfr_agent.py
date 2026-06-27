import numpy as np

from abstraction.abstraction import Abstraction
from agents.cfr_agent import CFRAgent
from config import CFR_LIVE_ROLLOUTS
from game.betting import BettingState
from game.deck import Deck
from game.game_tree import GameState
from solver.strategy import save_strategy
from solver.training import run_cfr_training


def _random_state(rng: np.random.Generator) -> GameState:
    """Deal a fresh hand and take a random number of random legal actions
    (dealing chance-node cards as needed), stopping before a terminal."""
    deck = Deck(rng)
    deck.shuffle()
    hole_cards = [deck.deal(2), deck.deal(2)]
    state = GameState(BettingState.initial(), [], hole_cards, "")

    steps = int(rng.integers(0, 10))
    for _ in range(steps):
        if state.is_terminal():
            break
        if state.is_chance_node():
            state = state.deal_cards(deck.deal(state.cards_needed_for_chance()))
            continue
        action = rng.choice(state.legal_actions())
        state = state.apply_action(action)
    return state


def test_act_always_returns_legal_action_over_1000_states(tmp_path):
    rng = np.random.default_rng(0)
    abstraction = Abstraction.load(rng, n_rollouts=CFR_LIVE_ROLLOUTS)

    info_sets = run_cfr_training(200, abstraction, rng)
    strategy_path = str(tmp_path / "strategy.pkl")
    save_strategy(info_sets, strategy_path)

    agent = CFRAgent(strategy_path, abstraction)

    for _ in range(1000):
        state = _random_state(rng)
        if state.is_terminal():
            continue
        action = agent.act(state, rng)
        assert action in state.legal_actions()
