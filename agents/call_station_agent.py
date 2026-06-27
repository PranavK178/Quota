import numpy as np

from game.game_tree import GameState


class CallStationAgent:
    """Never folds: calls/checks whenever possible."""

    def act(self, state: GameState, rng: np.random.Generator) -> str:
        actions = state.legal_actions()
        return "call" if "call" in actions else next(a for a in actions if a != "fold")
