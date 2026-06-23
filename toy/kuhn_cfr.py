"""Vanilla CFR on Kuhn poker: a minimal, isolated 3-card / 1-round game used
to validate the CFR implementation before wiring it up to the real HULHE
game tree. Deliberately does not reuse `game.game_tree.GameState`.

Cards are 0=Jack, 1=Queen, 2=King. Actions are "p" (pass: check or fold) and
"b" (bet: bet or call). This mirrors the classic Kuhn poker CFR pseudocode
from Neller & Lanctot, "An Introduction to Counterfactual Regret
Minimization".
"""
import numpy as np

from solver.info_set import InfoSet

ACTIONS = ["p", "b"]


def _terminal_payoff(cards: list[int], history: str, player: int) -> float | None:
    """Payoff for `player` if `history` is terminal, else None."""
    plays = len(history)
    if plays <= 1:
        return None

    terminal_pass = history[-1] == "p"
    double_bet = history[-2:] == "bb"
    opponent = 1 - player
    player_card_higher = cards[player] > cards[opponent]

    if terminal_pass:
        if history == "pp":
            return 1.0 if player_card_higher else -1.0
        return 1.0
    if double_bet:
        return 2.0 if player_card_higher else -2.0
    return None


def cfr(
    cards: list[int],
    history: str,
    p0: float,
    p1: float,
    info_sets: dict[str, InfoSet],
) -> float:
    """Recursive vanilla CFR over the Kuhn game tree. Returns the expected
    utility of this subtree for the player to act."""
    plays = len(history)
    player = plays % 2

    payoff = _terminal_payoff(cards, history, player)
    if payoff is not None:
        return payoff

    info_set_key = f"{cards[player]}{history}"
    info_set = info_sets.setdefault(info_set_key, InfoSet(len(ACTIONS)))
    strategy = info_set.current_strategy()

    action_utils = np.zeros(len(ACTIONS))
    for i, action in enumerate(ACTIONS):
        next_history = history + action
        if player == 0:
            action_utils[i] = -cfr(cards, next_history, p0 * strategy[i], p1, info_sets)
        else:
            action_utils[i] = -cfr(cards, next_history, p0, p1 * strategy[i], info_sets)

    node_util = float(np.dot(strategy, action_utils))

    reach = p0 if player == 0 else p1
    cf_reach = p1 if player == 0 else p0
    info_set.regret_sum += cf_reach * (action_utils - node_util)
    info_set.strategy_sum += reach * strategy

    return node_util


def train_kuhn_cfr(
    iterations: int, rng: np.random.Generator
) -> tuple[dict[str, InfoSet], float]:
    """Run vanilla CFR for `iterations` dealt hands. Returns the trained
    info sets and the average game value for player 0."""
    info_sets: dict[str, InfoSet] = {}
    cards = [0, 1, 2]
    util_sum = 0.0
    for _ in range(iterations):
        rng.shuffle(cards)
        util_sum += cfr(cards, "", 1.0, 1.0, info_sets)
    return info_sets, util_sum / iterations
