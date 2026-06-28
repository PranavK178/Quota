import numpy as np

from abstraction.card_abstraction import canonical_preflop, hand_strength_features
from config import CFR_LIVE_ROLLOUTS
from game.game_tree import GameState


class HeuristicAgent:
    """A simple equity-threshold agent: raises with strong hands, calls
    with playable ones, folds otherwise (respecting pot odds postflop)."""

    def __init__(self, preflop_equity_table: dict[str, float], n_rollouts: int = CFR_LIVE_ROLLOUTS):
        self.preflop_equity_table = preflop_equity_table
        self.n_rollouts = n_rollouts

    def act(self, state: GameState, rng: np.random.Generator) -> str:
        actions = state.legal_actions()
        facing_bet = "fold" in actions
        check_or_call = "call"  # "call" also represents "check" when nothing to call

        if state.betting.street == 0:
            hand_class = canonical_preflop(state.hole_cards[state.to_act])
            equity = self.preflop_equity_table[hand_class]
            if equity >= 0.60 and "raise" in actions:
                return "raise"
            if equity >= 0.45:
                return check_or_call
            return "fold" if facing_bet else check_or_call

        hole = state.hole_cards[state.to_act]
        e_hs, _ = hand_strength_features(hole, state.board, self.n_rollouts, rng)
        if e_hs >= 0.65 and "raise" in actions:
            return "raise"
        if facing_bet:
            to_call = state.betting.to_call()
            pot_odds = to_call / (state.betting.pot + to_call)
            return check_or_call if e_hs >= pot_odds else "fold"
        return check_or_call
