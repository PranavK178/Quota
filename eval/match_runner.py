import numpy as np

from config import BIG_BLIND
from game.betting import BettingState
from game.deck import Deck
from game.game_tree import GameState


def _play_hand(agents: list, rng: np.random.Generator) -> float:
    """Play one hand to completion. Returns player 0's utility in chips."""
    deck = Deck(rng)
    deck.shuffle()
    hole_cards = [deck.deal(2), deck.deal(2)]
    state = GameState(BettingState.initial(), [], hole_cards, "")

    while not state.is_terminal():
        if state.is_chance_node():
            state = state.deal_cards(deck.deal(state.cards_needed_for_chance()))
        else:
            action = agents[state.to_act].act(state, rng)
            state = state.apply_action(action)

    return state.utility(0)


def run_match(agent_a, agent_b, n_hands: int, rng: np.random.Generator) -> list[float]:
    """Play `n_hands` hands between `agent_a` and `agent_b`. Returns
    agent_a's winnings per hand, in big blinds."""
    winnings = []
    for _ in range(n_hands):
        utility_p0 = _play_hand([agent_a, agent_b], rng)
        winnings.append(utility_p0 / BIG_BLIND)
    return winnings
