"""Minimal CLI to play one hand of heads-up limit hold'em against the
trained CFRAgent. Pure wrapper around GameState + CFRAgent -- no new game
logic.
"""
import numpy as np

from abstraction.abstraction import Abstraction
from agents.cfr_agent import CFRAgent
from config import CFR_LIVE_ROLLOUTS, RANDOM_SEED
from game.betting import BettingState
from game.deck import Deck
from game.game_tree import GameState

HUMAN = 0
CFR = 1


def card_str(card: int) -> str:
    ranks = "23456789TJQKA"
    suits = "cdhs"
    return f"{ranks[card // 4]}{suits[card % 4]}"


def cards_str(cards: list[int]) -> str:
    return " ".join(card_str(c) for c in cards)


def prompt_human_action(state: GameState) -> str:
    actions = state.legal_actions()
    while True:
        choice = input(f"Your action {actions}: ").strip().lower()
        if choice in actions:
            return choice
        print(f"Invalid action. Choose one of: {actions}")


def main():
    rng = np.random.default_rng(RANDOM_SEED)
    abstraction = Abstraction.load(rng, n_rollouts=CFR_LIVE_ROLLOUTS)
    cfr_agent = CFRAgent("checkpoints/final_strategy.pkl", abstraction)

    deck = Deck(rng)
    deck.shuffle()
    hole_cards = [deck.deal(2), deck.deal(2)]
    state = GameState(BettingState.initial(), [], hole_cards, "")

    print(f"Your hole cards: {cards_str(hole_cards[HUMAN])}")

    while not state.is_terminal():
        if state.is_chance_node():
            state = state.deal_cards(deck.deal(state.cards_needed_for_chance()))
            print(f"Board: {cards_str(state.board)}")
            continue

        if state.to_act == HUMAN:
            action = prompt_human_action(state)
        else:
            action = cfr_agent.act(state, rng)
            print(f"CFRAgent action: {action}")
        state = state.apply_action(action)

    print(f"History: {state.history}")
    result = state.utility(HUMAN)
    if result > 0:
        print(f"You win {result} chips.")
    elif result < 0:
        print(f"You lose {-result} chips.")
    else:
        print("Chop pot.")


if __name__ == "__main__":
    main()
